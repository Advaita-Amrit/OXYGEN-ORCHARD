import faulthandler # <-- ADD THIS
faulthandler.enable() # <-- AND THIS. This must be at the very top.

from flask import Flask, render_template, request, send_from_directory
from PIL import Image
import io
import os
import traceback
from prediction_algo import *
import matplotlib
matplotlib.use('agg')
from flask import jsonify

# --- 1. Define Paths ---
APP_ROOT = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_url_path='/static')
output_images_folder = os.path.join(APP_ROOT, 'output images')
model_file_path = os.path.join(APP_ROOT, 'verison3', 'last.pt')

# --- 2. Create Directory ---
os.makedirs(output_images_folder, exist_ok=True)
print(f"--- App Root: {APP_ROOT} ---")
print(f"--- Model Path: {model_file_path} ---")
print(f"--- Output Folder: {output_images_folder} ---")


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/model')
def model():
    product_description = "This is the product description from the backend."
    return render_template('upload.html', product_description=product_description)


@app.route('/upload', methods=['POST'])
def upload_file():
    try:
        print("\n--- UPLOAD ROUTE HIT ---")
        if 'upload_file' in request.files:
            file = request.files['upload_file']
            print(f"--- File found: {file.filename} ---")
            if file.filename != '':
                file_data = file.read()
                pil_image = Image.open(io.BytesIO(file_data))
                print("--- Image opened by PIL ---")

                save_path = os.path.join(output_images_folder, 'output.jpg')
                pil_image.save(save_path, format='JPEG')
                print(f"--- Image saved to: {save_path} ---")

                print("--- CALLING gis() MODEL... ---")
                image_and_model = gis(image_path=save_path, model_path=model_file_path)
                print("--- gis() MODEL CALL SUCCEEDED ---")

                trees_area, building_area, extra_area = image_and_model.pred_plotting(scale=100, figsize=(10, 10))
                image_and_model.comparision_plot()
                print("--- PLOTTING SUCCEEDED ---")

                tree_count = trees_area / 0.4
                before = round((tree_count * 35) // 1000, 2)
                # ...
                tree_count = int(trees_area + extra_area) / 0.4
                after = round((tree_count * 35) // 1000, 2)

                # --- THIS IS THE FIX ---
                percent = 0
                if before > 0:
                    # Calculate the percentage increase (the "hike")
                    percent = round(((after - before) / before) * 100, 2)
                elif after > 0:
                    percent = 100.0 # Or some other value if starting from 0
                # -----------------------
                
                sugestion = f"Before utilising extra space the Carbon absorption rate is {before} tonnes per year\nAfter utilising extra space the Carbon absorption rate is {after} tonnes per year\nIf Utilised there will be a hike of {percent}% in Carbon Absorption rate"
                # ...
                print("--- ALL PROCESSING DONE, SENDING JSON ---")
                response_data = {'sugestion': sugestion}
                return jsonify(response_data)
        
        print("--- ERROR: 'upload_file' not in request.files ---")
        return jsonify({'error': 'No file uploaded.'}), 400
    
    except BaseException as e: 
        print("\n!!!!!!!!!! SILENT CRASH CAUGHT (BaseException) !!!!!!!!!!")
        print(f"--- Error Type: {type(e)} ---")
        print(f"--- Error Details: {e} ---")
        traceback.print_exc()
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n")
        return jsonify({'error': 'Server crashed (BaseException caught).'}), 500


@app.route('/output_images/<path:filename>')
def uploaded_file(filename):
    return send_from_directory(output_images_folder, filename)


if __name__ == '__main__':
    app.run(debug=True)