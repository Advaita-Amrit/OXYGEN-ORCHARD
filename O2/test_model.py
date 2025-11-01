import os
from prediction_algo import *
import faulthandler # Enable fault handler just in case

faulthandler.enable()

print("--- 1. SCRIPT STARTED ---")

try:
    # --- Setup paths (same as in app.py) ---
    APP_ROOT = os.path.dirname(os.path.abspath(__file__))
    model_file_path = os.path.join(APP_ROOT, 'verison3', 'last.pt')
    
    # --- IMPORTANT: We need an image to test with ---
    # Make sure 'output.jpg' exists in your 'output images' folder
    # You can just copy your '1.jpeg' and rename it 'output.jpg'
    image_to_test = os.path.join(APP_ROOT, 'output images', 'output.jpg')

    print(f"--- 2. App Root: {APP_ROOT}")
    print(f"--- 3. Loading Model: {model_file_path}")
    print(f"--- 4. Loading Image: {image_to_test}")

    # --- Check if files exist ---
    if not os.path.exists(model_file_path):
        print("\n!!!!!!!!!! ERROR: Model file NOT FOUND !!!!!!!!!!!")
        print(f"File not at: {model_file_path}")
    elif not os.path.exists(image_to_test):
        print("\n!!!!!!!!!! ERROR: Image file NOT FOUND !!!!!!!!!!!")
        print(f"Please create a test image at: {image_to_test}")
    else:
        print("\n--- 5. Files found. CALLING gis() MODEL... ---")
        
        # --- This is the line that is crashing your app ---
        image_and_model = gis(image_path=image_to_test, model_path=model_file_path)
        
        print("--- 6. gis() MODEL CALL SUCCEEDED ---")

        trees_area, building_area, extra_area = image_and_model.pred_plotting(scale=100, figsize=(10, 10))
        image_and_model.comparision_plot()

        print("--- 7. PREDICTION AND PLOTTING SUCCEEDED! ---")
        print(f"--- Areas: {trees_area}, {building_area}, {extra_area} ---")
        print("\n--- TEST COMPLETE. If you see this, the model script is working. ---")

except Exception as e:
    print(f"\n!!!!!!!!!! PYTHON ERROR CAUGHT !!!!!!!!!!!")
    print(f"--- Error: {e} ---")
    import traceback
    traceback.print_exc()