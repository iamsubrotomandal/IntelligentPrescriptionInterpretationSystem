#!/usr/bin/env python3
"""
Startup script for the Medical Prescription OCR Flask app.
This script avoids auto-reload issues with heavy ML libraries.
"""

import os
import sys

# Set environment variable to prevent auto-reload issues
os.environ['FLASK_ENV'] = 'production'
os.environ['WERKZEUG_RUN_MAIN'] = 'true'

# Import and run the Flask app
from app import app

if __name__ == '__main__':
    print("Starting Medical Prescription OCR Application...")
    print("Server will be available at: http://127.0.0.1:5000")
    print("Press CTRL+C to stop the server")
    
    try:
        app.run(
            host='127.0.0.1', 
            port=5000, 
            debug=False, 
            threaded=True,
            use_reloader=False
        )
    except KeyboardInterrupt:
        print("\nServer stopped by user")
    except Exception as e:
        print(f"Error starting server: {e}")
