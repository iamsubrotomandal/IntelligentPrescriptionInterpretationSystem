
import argparse
import json
import traceback
from typing import Tuple, List

import cv2
import editdistance
from path import Path
from detecor import helpercode
from dataloader_iam import DataLoaderIAM, Batch
from model import Model, DecoderType
from preprocessor import Preprocessor
from main_app import crop_words
import tensorflow as tf
import os
import pandas as pd
from fuzzywuzzy import process, fuzz

# Error logging utility
def log_error(e, location):
    tb = traceback.format_exc()
    error_entry = {
        'error': str(e),
        'traceback': tb,
        'type': type(e).__name__,
        'location': location,
        'timestamp': pd.Timestamp.now().isoformat()
    }
    try:
        with open('error_log.json', 'a') as logf:
            logf.write(json.dumps(error_entry) + '\n')
    except Exception as log_e:
        print(f"Failed to log error: {log_e}")
    print(f"[ERROR] in {location}: {e}\n{tb}")
def all_task():
                                crop_words()
                                tf.compat.v1.reset_default_graph()
                                
                                # Initialize analysis output capture
                                analysis_output = []
                                analysis_results = []  # Store structured analysis data

                                #with open('img_names_sequence.txt',"r") as f:
                                #    list_imgs = f.readlines()
                                # Define the folder and output file
                                folder_path = 'runs/detect/exp/crops/medicine'
                                output_file = 'img_names_sequence.txt'

                                # Get list of all image files in the folder
                                image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

                                # Build full paths
                                image_paths = [os.path.join(folder_path, file) for file in image_files]

                                # Write paths to the output file (overwriting if it already exists)
                                with open(output_file, 'w') as f:
                                    for path in image_paths:
                                        f.write(f"{path}\n")

                                print(f"Saved {len(image_paths)} image paths to {output_file}")


                                with open('img_names_sequence.txt',"r") as f:
                                    list_imgs = f.readlines()

def all_task():
    try:
        try:
            crop_words()
        except Exception as e:
            log_error(e, 'YOLOv5 crop_words')
            raise
        try:
            tf.compat.v1.reset_default_graph()
        except Exception as e:
            log_error(e, 'TensorFlow reset_default_graph')
        # Initialize analysis output capture
        analysis_output = []
        analysis_results = []  # Store structured analysis data
        # Define the folder and output file
        folder_path = 'runs/detect/exp/crops/medicine'
        output_file = 'img_names_sequence.txt'
        try:
            image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            image_paths = [os.path.join(folder_path, file) for file in image_files]
            with open(output_file, 'w') as f:
                for path in image_paths:
                    f.write(f"{path}\n")
            print(f"Saved {len(image_paths)} image paths to {output_file}")
        except Exception as e:
            log_error(e, 'Image file listing/writing')
            raise
        try:
            with open('img_names_sequence.txt',"r") as f:
                list_imgs = f.readlines()
            grades = [img.strip('\n') for img in list_imgs]
        except Exception as e:
            log_error(e, 'Reading img_names_sequence.txt')
            raise
        print(list_imgs)
        result_sentence = []
        class FilePaths:
            fn_char_list = 'model/charList.txt'
            fn_summary = 'model/summary.json'
            fn_corpus = 'data/corpus.txt'
        def get_img_height() -> int:
            return 32
        def get_img_size(line_mode: bool = False) -> Tuple[int, int]:
            if line_mode:
                return 256, get_img_height()
            return 128, get_img_height()
        def infer(model: Model, fn_img: Path) -> None:
            try:
                img = cv2.imread(fn_img, cv2.IMREAD_GRAYSCALE)
                assert img is not None
            except Exception as e:
                log_error(e, f'Image loading/preprocessing: {fn_img}')
                return ''
            try:
                preprocessor = Preprocessor(get_img_size(), dynamic_width=True, padding=16)
                img = preprocessor.process_img(img)
                batch = Batch([img], None, 1)
                recognized, probability = model.infer_batch(batch, True)
                return recognized[0]
            except Exception as e:
                log_error(e, f'CNN-RNN inference: {fn_img}')
                return ''
        def main1():
            try:
                parser = argparse.ArgumentParser()
                parser.add_argument('--mode', choices=['infer'], default='infer')
                parser.add_argument('--decoder', choices=['bestpath', 'beamsearch', 'wordbeamsearch'], default='bestpath')
                parser.add_argument('--batch_size', help='Batch size.', type=int, default=100)
                parser.add_argument('--data_dir', help='Directory containing IAM dataset.', type=Path, required=False)
                parser.add_argument('--fast', help='Load samples from LMDB.', action='store_true')
                parser.add_argument('--line_mode', help='Train to read text lines instead of single words.', action='store_true')
                parser.add_argument('--img_file', help='Image used for inference.', type=Path, default='data/word.png')
                parser.add_argument('--early_stopping', help='Early stopping epochs.', type=int, default=25)
                parser.add_argument('--dump', help='Dump output of NN to CSV file(s).', action='store_true')
                args = parser.parse_args()
                decoder_mapping = {'bestpath': DecoderType.BestPath,
                                   'beamsearch': DecoderType.BeamSearch,
                                   'wordbeamsearch': DecoderType.WordBeamSearch}
                decoder_type = decoder_mapping[args.decoder]
                if args.mode in ['train', 'validate']:
                    print("not needed")
                elif args.mode == 'infer':
                    try:
                        model = Model(list(open(FilePaths.fn_char_list).read()), decoder_type, must_restore=True, dump=args.dump)
                    except Exception as e:
                        log_error(e, 'Model initialization')
                        return []
                    try:
                        from trocr_ocr import recognize_with_trocr
                    except Exception as e:
                        log_error(e, 'Importing trocr_ocr')
                        return []
                    try:
                        with open('medicine_names.txt', 'r') as medfile:
                            medicine_list = [line.strip() for line in medfile]
                    except Exception as e:
                        log_error(e, 'Loading medicine_names.txt')
                        return []
                    header_line1 = "\n" + "="*200
                    header_line2 = "MEDICAL PRESCRIPTION OCR PROCESSING RESULTS"
                    header_line3 = "="*200
                    header_line4 = f"|{'IMAGE':<20}|{'CNN-RNN RAW':<15}|{'CNN-RNN FUZZY':<25}|{'TrOCR RAW':<15}|{'TrOCR FUZZY':<25}|{'ENSEMBLE PICK':<20}|{'ENSEMBLE FUZZY':<25}|{'FINAL PICK':<15}|"
                    header_line5 = "|" + "-"*20 + "|" + "-"*15 + "|" + "-"*25 + "|" + "-"*15 + "|" + "-"*25 + "|" + "-"*20 + "|" + "-"*25 + "|" + "-"*15 + "|"
                    print(header_line1)
                    print(header_line2)
                    print(header_line3)
                    print(header_line4)
                    print(header_line5)
                    analysis_output.extend([header_line1, header_line2, header_line3, header_line4, header_line5])
                    for xyz in grades:
                        try:
                            # CNN-RNN prediction
                            resullt_word_pred1 = infer(model, xyz)
                        except Exception as e:
                            log_error(e, f'CNN-RNN prediction: {xyz}')
                            resullt_word_pred1 = ''
                        try:
                            # TrOCR prediction
                            try:
                                trocr_pred, trocr_conf = recognize_with_trocr(xyz)
                            except Exception as e:
                                log_error(e, f'TrOCR prediction: {xyz}')
                                trocr_pred, trocr_conf = '', 0.0
                            corrections = {"sho": "Dolo", "swol": "Dolo", "assur": "Bilasure", "m": "Cepodem"}
                            cnn_pred_corr = corrections.get(resullt_word_pred1, resullt_word_pred1)
                            trocr_pred_corr = corrections.get(trocr_pred, trocr_pred)
                            def get_partial_fuzzy_score(pred, medlist):
                                try:
                                    match, score = process.extractOne(pred, medlist, scorer=fuzz.partial_ratio)
                                    return match, score / 100.0
                                except Exception as e:
                                    log_error(e, f'Fuzzy matching: {pred}')
                                    return '', 0.0
                            # Get fuzzy matches for CNN-RNN and TrOCR outputs
                            cnn_match, cnn_score = get_partial_fuzzy_score(cnn_pred_corr, medicine_list)
                            trocr_match, trocr_score = get_partial_fuzzy_score(trocr_pred_corr, medicine_list)
                            
                            # Determine ensemble pick (conflict resolution logic)
                            if cnn_pred_corr and trocr_pred_corr:
                                try:
                                    import editdistance
                                    dist = editdistance.eval(cnn_pred_corr, trocr_pred_corr)
                                    maxlen = max(len(cnn_pred_corr), len(trocr_pred_corr))
                                    conflict = (maxlen > 0 and dist / maxlen > 0.15)
                                except Exception:
                                    conflict = (cnn_pred_corr != trocr_pred_corr)
                            else:
                                conflict = False
                            
                            # Ensemble logic: if no conflict, pick longer/better one; if conflict, pick based on confidence
                            if not conflict and (cnn_pred_corr or trocr_pred_corr):
                                ensemble_pick = cnn_pred_corr if len(cnn_pred_corr) >= len(trocr_pred_corr) else trocr_pred_corr
                            elif conflict:
                                # In case of conflict, compare fuzzy scores first and pick the better one
                                temp_cnn_match, temp_cnn_score = get_partial_fuzzy_score(cnn_pred_corr, medicine_list) if cnn_pred_corr else ('', 0.0)
                                temp_trocr_match, temp_trocr_score = get_partial_fuzzy_score(trocr_pred_corr, medicine_list) if trocr_pred_corr else ('', 0.0)
                                if temp_cnn_score >= temp_trocr_score:
                                    ensemble_pick = cnn_pred_corr
                                else:
                                    ensemble_pick = trocr_pred_corr
                            else:
                                ensemble_pick = cnn_pred_corr or trocr_pred_corr or ''
                            
                            # Get ensemble fuzzy match
                            ensemble_match, ensemble_score = get_partial_fuzzy_score(ensemble_pick, medicine_list) if ensemble_pick else ('', 0.0)
                            
                            # Determine final pick (highest score among all three)
                            candidates = []
                            if cnn_match and cnn_score > 0:
                                candidates.append((cnn_match, cnn_score, 'CNN-RNN'))
                            if trocr_match and trocr_score > 0:
                                candidates.append((trocr_match, trocr_score, 'TrOCR'))
                            if ensemble_match and ensemble_score > 0:
                                candidates.append((ensemble_match, ensemble_score, 'Ensemble'))
                            
                            if candidates:
                                best_match, best_score, best_source = max(candidates, key=lambda x: x[1])
                                final_output = best_match if best_score >= 0.4 else 'Unknown'
                            else:
                                final_output = 'Unknown'
                                best_score = 0.0
                                best_source = 'None'

                            image_name = xyz.split('\\')[-1] if '\\' in xyz else xyz.split('/')[-1]
                            
                            # Format output strings
                            cnn_raw = resullt_word_pred1[:15] if resullt_word_pred1 else ''
                            trocr_raw = trocr_pred[:15] if trocr_pred else ''
                            cnn_fuzzy_str = f"{cnn_match}({cnn_score:.2f})" if cnn_match else 'None(0.00)'
                            trocr_fuzzy_str = f"{trocr_match}({trocr_score:.2f})" if trocr_match else 'None(0.00)'
                            ensemble_pick_str = ensemble_pick[:20] if ensemble_pick else 'None'
                            ensemble_fuzzy_str = f"{ensemble_match}({ensemble_score:.2f})" if ensemble_match else 'None(0.00)'
                            final_str = f"{final_output}({best_source}-{best_score:.2f})" if final_output != 'Unknown' else f"Unknown({best_source}-{best_score:.2f})"

                            row_line = f"|{image_name:<20}|{cnn_raw:<15}|{cnn_fuzzy_str:<25}|{trocr_raw:<15}|{trocr_fuzzy_str:<25}|{ensemble_pick_str:<20}|{ensemble_fuzzy_str:<25}|{final_str:<15}|"
                            separator_line = "|" + "-"*20 + "|" + "-"*15 + "|" + "-"*25 + "|" + "-"*15 + "|" + "-"*25 + "|" + "-"*20 + "|" + "-"*25 + "|" + "-"*15 + "|"
                            print(row_line)
                            print(separator_line)
                            analysis_output.extend([row_line, separator_line])
                            analysis_results.append({
                                'image': image_name,
                                'cnn_raw': resullt_word_pred1,
                                'cnn_corrected': cnn_pred_corr,
                                'cnn_fuzzy_match': cnn_match,
                                'cnn_fuzzy_score': cnn_score,
                                'trocr_raw': trocr_pred,
                                'trocr_corrected': trocr_pred_corr,
                                'trocr_fuzzy_match': trocr_match,
                                'trocr_fuzzy_score': trocr_score,
                                'ensemble_pick': ensemble_pick,
                                'ensemble_fuzzy_match': ensemble_match,
                                'ensemble_fuzzy_score': ensemble_score,
                                'final_result': final_output,
                                'final_score': best_score,
                                'final_source': best_source
                            })
                            result_sentence.append((resullt_word_pred1, trocr_pred))
                        except Exception as e:
                            log_error(e, f'Pipeline for image: {xyz}')
                            result_sentence.append(('', ''))
                    summary_line1 = "\n" + "="*200
                    summary_line2 = "FINAL PREDICTION SUMMARY:"
                    summary_line3 = "="*200
                    summary_line4 = f"Total medicines detected: {len(result_sentence)}"
                    # Extract raw predictions for display (tuples of (cnn, trocr))
                    raw_predictions = [f"CNN:{pred[0][:10]}|TrOCR:{pred[1][:10]}" if isinstance(pred, tuple) and len(pred) == 2 else str(pred) for pred in result_sentence]
                    summary_line5 = f"Raw predictions (CNN|TrOCR): {', '.join(raw_predictions)}"
                    summary_line6 = "="*200
                    print(summary_line1)
                    print(summary_line2)
                    print(summary_line3)
                    print(summary_line4)
                    print(summary_line5)
                    print(summary_line6)
                    analysis_output.extend([summary_line1, summary_line2, summary_line3, summary_line4, summary_line5, summary_line6])
                    global_analysis_data = {
                        'output': '\n'.join(analysis_output),
                        'total_medicines': len(result_sentence),
                        'final_predictions': ', '.join(raw_predictions),
                        'detailed_analysis': analysis_results
                    }
                    try:
                        with open('analysis_data.json', 'w') as f:
                            json.dump(global_analysis_data, f)
                    except Exception as e:
                        log_error(e, 'Writing analysis_data.json')
                    return result_sentence
            except Exception as e:
                log_error(e, 'main1 pipeline')
                return []
        p = main1()
        return p
    except Exception as e:
        log_error(e, 'all_task pipeline')
        return []
                                    


