from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the model - ensure the path matches your GitHub structure
model_path = os.path.join('model', 'house_price_model.pkl')
model = joblib.load(model_path)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Extract features from form using the 'name' attributes in index.html
        input_features = [
            float(request.form['OverallQual']),
            float(request.form['GrLivArea']),
            float(request.form['GarageCars']),
            float(request.form['TotalBsmtSF']),
            float(request.form['FullBath']),
            float(request.form['YearBuilt'])
        ]
        
        # Convert to numpy array and reshape for prediction
        final_features = np.array([input_features])
        prediction = model.predict(final_features)
        
        # Format the result to 2 decimal places with commas
        output = "{:,.2f}".format(prediction[0])
        
        return render_template('index.html', 
                               prediction_text=f'Estimated House Price: ${output}')
    
    except Exception as e:
        return render_template('index.html', 
                               prediction_text=f'Error in calculation: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)