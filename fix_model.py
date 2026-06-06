import zipfile
import json

original_model = "ddos_lstm.keras"
cleaned_model = "ddos_lstm_clean.keras"

def remove_bad_keys(obj):
    """Recursively search for and destroy the quantization_config key"""
    if isinstance(obj, dict):
        return {k: remove_bad_keys(v) for k, v in obj.items() if k != 'quantization_config'}
    elif isinstance(obj, list):
        return [remove_bad_keys(item) for item in obj]
    return obj

print("🛠️ Opening Colab model file...")
with zipfile.ZipFile(original_model, 'r') as zin:
    with zipfile.ZipFile(cleaned_model, 'w') as zout:
        for item in zin.infolist():
            if item.filename == 'config.json':
                print("🧹 Found config.json, safely parsing and cleaning JSON...")
                # Read and parse the JSON properly
                raw_data = zin.read(item.filename).decode('utf-8')
                config_dict = json.loads(raw_data)
                
                # Clean the dictionary
                clean_dict = remove_bad_keys(config_dict)
                
                # Convert back to a perfectly formatted JSON string
                clean_data = json.dumps(clean_dict)
                zout.writestr(item, clean_data)
            else:
                zout.writestr(item, zin.read(item.filename))

print(f"✅ Success! Saved perfectly formatted fixed model as: {cleaned_model}")