# Importing essential libraries and modules
from flask import Flask, render_template, request, send_from_directory
import numpy as np
import pandas as pd
from fuzzywuzzy import fuzz, process
import os
import sys

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Global variables to store analysis data
analysis_data = {
    'output': '',
    'total_medicines': 0,
    'final_predictions': '',
    'lowest_price_details_df': None,
    'full_details_df': None,
    'detailed_analysis': []  # Store structured analysis data
}

# Disable Flask auto-reloader for heavy ML libraries
if os.environ.get('WERKZEUG_RUN_MAIN') != 'true':
    # This code will only run once, not on reloader restart
    pass

# render home page
@app.route('/')
def home():
    title = 'medical prescription'
    return render_template('index.html', title=title) 

# render crop recommendation form page
@app.route('/apis', methods=['GET', 'POST'])
def disease_prediction():
    title = 'medical prescription'

    if request.method == 'POST':
        import traceback
        import json
        try:
            file = request.files.get('file')

            if file:
                img1 = file.read()
                with open('input.png', 'wb') as f:
                    f.write(img1)

                print("Image saved successfully, starting processing...")

                from application_both_models import all_task
                # --- OCR retry logic ---
                max_retries = 2
                prediction = None
                for attempt in range(max_retries + 1):
                    try:
                        prediction = all_task()
                        # Check for null/garbled predictions (empty or only non-alphanumeric)
                        if prediction and all(any(c.isalnum() for c in p) for p in prediction):
                            break
                        else:
                            print(f"OCR returned null/garbled prediction, retrying ({attempt+1})...")
                    except Exception as ocr_e:
                        print(f"OCR error: {ocr_e}")
                        if attempt == max_retries:
                            raise

                print(f"Prediction completed: {prediction}")

                # Load actual medicine names from the text file
                with open('medicine_names.txt', 'r') as file:
                    actual_medicine_names = [line.strip() for line in file]
                # Load the master medicine data file
                master_data = pd.read_csv('medicine_data_master.csv')

                # Get canonical medicine names for fuzzy matching
                canonical_names = master_data['Drug'].unique().tolist()

                # --- Enhanced fallback and conflict resolution logic ---
                # Fallback Strategy:
                # a. token_sort_ratio ≥ 85% → auto-accept match
                # b. token_sort_ratio < 85% → fallback to partial_ratio
                #    - If partial_ratio ≥ 85% → accept
                #    - If both < 50 → 'Unable to Determine'
                #    - Else, use best available
                improved_predictions = []
                for pred in (prediction or []):
                    # Support both tuple (cnn, trocr) and string (legacy)
                    if isinstance(pred, tuple) and len(pred) == 2:
                        cnn_pred, trocr_pred = pred
                    else:
                        cnn_pred = trocr_pred = pred
                    # Clean up predictions
                    cnn_pred = cnn_pred if cnn_pred and any(c.isalnum() for c in cnn_pred) else ''
                    trocr_pred = trocr_pred if trocr_pred and any(c.isalnum() for c in trocr_pred) else ''
                    # Ensemble/conflict logic
                    if not cnn_pred and not trocr_pred:
                        ensemble_pred = ''
                    else:
                        if cnn_pred and trocr_pred:
                            try:
                                import editdistance
                                dist = editdistance.eval(cnn_pred, trocr_pred)
                                maxlen = max(len(cnn_pred), len(trocr_pred))
                                conflict = (maxlen > 0 and dist / maxlen > 0.15)
                            except Exception:
                                conflict = (cnn_pred != trocr_pred)
                        else:
                            conflict = False
                        
                        # Ensemble logic: if no conflict, pick longer/better one; if conflict, pick based on fuzzy scores
                        if not conflict:
                            ensemble_pred = cnn_pred if len(cnn_pred) >= len(trocr_pred) else trocr_pred
                        elif conflict:
                            # In case of conflict, compare fuzzy scores and pick the better one
                            temp_cnn_match, temp_cnn_score = process.extractOne(cnn_pred, canonical_names, scorer=fuzz.token_sort_ratio)
                            temp_trocr_match, temp_trocr_score = process.extractOne(trocr_pred, canonical_names, scorer=fuzz.token_sort_ratio)
                            ensemble_pred = cnn_pred if temp_cnn_score >= temp_trocr_score else trocr_pred
                        else:
                            ensemble_pred = cnn_pred or trocr_pred
                    # Prepare all candidates for fuzzy matching
                    candidates = []
                    if cnn_pred:
                        candidates.append(('CNN-RNN', cnn_pred))
                    if trocr_pred:
                        candidates.append(('TrOCR', trocr_pred))
                    if ensemble_pred:
                        candidates.append(('Ensemble', ensemble_pred))
                    # Fuzzy match each candidate, keep best
                    best_match = None
                    best_score = -1
                    for label, candidate in candidates:
                        match, score = process.extractOne(candidate, canonical_names, scorer=fuzz.token_sort_ratio)
                        print(f"token_sort_ratio for {label} '{candidate}': {match} ({score})")
                        if score > best_score:
                            best_match = match
                            best_score = score
                        # If score is very high, break early
                        if score >= 95:
                            break
                        # Try partial_ratio as fallback if score < 85
                        if score < 85:
                            match2, score2 = process.extractOne(candidate, canonical_names, scorer=fuzz.partial_ratio)
                            print(f"partial_ratio for {label} '{candidate}': {match2} ({score2})")
                            if score2 > best_score:
                                best_match = match2
                                best_score = score2
                    # If no good match, set as 'Unable to Determine'
                    if best_score < 50 or not best_match:
                        improved_predictions.append('Unable to Determine')
                    else:
                        improved_predictions.append(best_match)

                # Early exit if we have no usable results
                if not prediction or len(improved_predictions) == 0 or all(p == 'Unable to Determine' for p in improved_predictions):
                    friendly_tips = [
                        'Use a clearer, higher-resolution photo with good lighting.',
                        'Ensure the prescription text is upright and fully visible.',
                        'Avoid glare, blur, or extreme angles.',
                        'If possible, crop closer to the medicine names before uploading.'
                    ]
                    return render_template(
                        'apis-result.html',
                        prediction="No medicines could be extracted",
                        lowest_price_details='',
                        full_details='',
                        title="Medical Prescription Detection",
                        has_results=False,
                        error_message="We couldn't extract any medicine names from this image.",
                        error_details=None,
                        tips=friendly_tips
                    )

                # Prepare Drug & Manufacturer and Additional Details tables
                lowest_price_details = []
                full_details_list = []
                for medicine_name in improved_predictions:
                    rows = master_data[master_data['Drug'] == medicine_name]
                    if not rows.empty:
                        rows_with_price = rows.dropna(subset=['Price'])
                        if not rows_with_price.empty:
                            min_price_row = rows_with_price.loc[rows_with_price['Price'].astype(float).idxmin()]
                        else:
                            min_price_row = rows.iloc[0]
                        lowest_price_details.append({
                            'Drug': medicine_name,
                            'Pharmaceutical Company': min_price_row['Company'] if pd.notnull(min_price_row['Company']) else 'Unknown',
                        })
                        full_details_list.append({
                            'Drug': medicine_name,
                            'Composition': min_price_row['Composition'] if pd.notnull(min_price_row['Composition']) else 'Unknown',
                            'Ailment': min_price_row['Ailment'] if pd.notnull(min_price_row['Ailment']) else 'Unknown',
                            'Symptoms': min_price_row['Symptoms'] if pd.notnull(min_price_row['Symptoms']) else 'Unknown',
                            'Age Restriction': min_price_row['Age Restriction'] if pd.notnull(min_price_row['Age Restriction']) else 'Unknown',
                            'Dosage': min_price_row['Dosage'] if pd.notnull(min_price_row['Dosage']) else 'Unknown',
                        })
                    else:
                        lowest_price_details.append({
                            'Drug': medicine_name,
                            'Pharmaceutical Company': 'Unknown',
                        })
                        full_details_list.append({
                            'Drug': medicine_name,
                            'Composition': 'Unknown',
                            'Ailment': 'Unknown',
                            'Symptoms': 'Unknown',
                            'Age Restriction': 'Unknown',
                            'Dosage': 'Unknown',
                        })

                lowest_price_details_df = pd.DataFrame(lowest_price_details)
                full_details_df = pd.DataFrame(full_details_list)

                analysis_data['lowest_price_details_df'] = lowest_price_details_df
                analysis_data['full_details_df'] = full_details_df

                # Try to load analysis data from the JSON file
                try:
                    with open('analysis_data.json', 'r') as f:
                        saved_analysis = json.load(f)
                        analysis_data.update(saved_analysis)
                        print(f"Loaded analysis data: {len(analysis_data.get('detailed_analysis', []))} entries")
                except Exception as e:
                    print(f"Could not load analysis data: {e}")
                    pass

                return render_template(
                    'apis-result.html',
                    prediction="The Prescribed Drugs are:",
                    lowest_price_details=lowest_price_details_df.to_html(classes='table table-striped text-center', index=False),
                    full_details=full_details_df.to_html(classes='table table-striped text-center', index=False),
                    title="Medical Prescription Detection",
                    has_results=True,
                    error_message=None,
                    error_details=None,
                    tips=None
                )
        except Exception as e:
            # Log exception with traceback
            tb = traceback.format_exc()
            error_entry = {
                'error': str(e),
                'traceback': tb,
                'type': type(e).__name__,
                'location': 'disease_prediction',
                'timestamp': pd.Timestamp.now().isoformat()
            }
            try:
                with open('error_log.json', 'a') as logf:
                    logf.write(json.dumps(error_entry) + '\n')
            except Exception as log_e:
                print(f"Failed to log error: {log_e}")
            print(tb)
            return render_template('apis.html', title=title, error=f"Error processing image: {str(e)}")
    return render_template('apis.html', title=title)


# Analysis route to display detailed OCR analysis
@app.route('/analysis')
def show_analysis():
    title = 'OCR Analysis'
    if not analysis_data['total_medicines']:
        return render_template('apis.html', title=title, error="No analysis data available. Please process an image first.")
    detailed_analysis = analysis_data.get('detailed_analysis', [])
    # Prepare cropped images list for preview
    crop_dir = os.path.join('runs', 'detect', 'exp', 'crops', 'medicine')
    cropped_images = []
    if os.path.exists(crop_dir):
        for fname in os.listdir(crop_dir):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                cropped_images.append(fname)
    return render_template(
        'analysis.html',
        total_medicines=analysis_data['total_medicines'],
        final_predictions=analysis_data['final_predictions'],
        analysis_data=detailed_analysis,
        cropped_images=cropped_images,
        title=title
    )

# Route to preview YOLOv5 processed prescription image
@app.route('/preview-processed')
def preview_processed():
    # The processed image is expected at runs/detect/exp/input.jpg
    return render_template('preview_processed.html')

# Route to preview cropped medicine name images
@app.route('/preview-cropped')
def preview_cropped():
    # List all images in runs/detect/exp/crops/medicine
    crop_dir = os.path.join('runs', 'detect', 'exp', 'crops', 'medicine')
    cropped_images = []
    if os.path.exists(crop_dir):
        for fname in os.listdir(crop_dir):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                cropped_images.append(f'/runs/detect/exp/crops/medicine/{fname}')
    return render_template('preview_cropped.html', cropped_images=cropped_images)

# Route to serve images from runs/detect/exp directory
@app.route('/runs/<path:filename>')
def serve_yolo_images(filename):
    """Serve static files from the YOLO output directory"""
    return send_from_directory('runs', filename)

# Results route to go back to results page
@app.route('/results')
def show_results():
    title = 'Medical Prescription Detection'
    
    # Check if results data exists
    if analysis_data['lowest_price_details_df'] is None:
        return render_template('apis.html', title=title, error="No results data available. Please process an image first.")
    
    return render_template(
        'apis-result.html',
        prediction="The Prescribed Drugs are:",
        lowest_price_details=analysis_data['lowest_price_details_df'].to_html(classes='table table-striped text-center', index=False),
    full_details=analysis_data['full_details_df'].to_html(classes='table table-striped text-center', index=False),
    title=title,
    has_results=True
    )

if __name__ == '__main__':
    # For development with reduced reloading issues
    app.run(host='127.0.0.1', port=5000, debug=False, threaded=True)
    
    # Alternative for development debugging (uncomment if needed):
    # app.run(debug=True, use_reloader=False, extra_files=[])