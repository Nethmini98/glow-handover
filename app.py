from flask import Flask, request, jsonify
import cv2
import dlib
import numpy as np
from scipy.spatial import distance
from imutils import face_utils
import os
import json
from datetime import datetime
import joblib
import pandas as pd


model = joblib.load('final_rf.joblib')
feature_encoders = joblib.load('final_rf_feature_encoders.joblib')
target_encoder = joblib.load('final_rf_target_encoder.joblib')

lip_model = joblib.load('lip_best_model.joblib')
lip_encoders = joblib.load('lip_encoders.joblib')
lip_target_encoder = joblib.load('lip_target_encoder.joblib')

# Flask App
app = Flask(__name__)

# Lip Shape Analyzer
class LipShapeAnalyzer:
    def __init__(self, model_path):
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(model_path)
        self.lip_points = {'outer': range(48, 60), 'inner': range(60, 68)}
        self.shape_definitions = {
            'Full': (0.45, 0.6, 2.5, 3.0, 0.15, 0.25),
            'Thin': (0.3, 0.45, 3.0, 3.5, 0.1, 0.15),
            'Heart': (0.4, 0.55, 2.3, 2.8, 0.25, 0.35),
            'Wide': (0.35, 0.5, 3.2, 3.8, 0.1, 0.2),
            'Round': (0.42, 0.58, 2.0, 2.5, 0.12, 0.18)
        }

    def analyze(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.detector(gray)
        results = []

        for face in faces:
            landmarks = self.predictor(gray, face)
            landmarks = np.array([[p.x, p.y] for p in landmarks.parts()])
            metrics = self._calculate_ratios(landmarks)
            dominant_shape, probabilities = self._classify_shape(metrics)
            results.append({
                'dominant_shape': dominant_shape,
                'probabilities': probabilities,
                'metrics': metrics
            })
        return results

    def _calculate_ratios(self, landmarks):
        outer = landmarks[self.lip_points['outer']]
        inner = landmarks[self.lip_points['inner']]
        height = distance.euclidean(outer[3], outer[9])
        width = distance.euclidean(outer[0], outer[6])
        upper_thickness = distance.euclidean(outer[3], inner[1])
        lower_thickness = distance.euclidean(outer[9], inner[5])
        bow_prominence = abs(outer[3][1] - outer[4][1]) / height
        return {
            'thickness_ratio': upper_thickness / lower_thickness if lower_thickness > 0 else 0.0,
            'width_ratio': width / height,
            'bow_prominence': bow_prominence
        }

    def _classify_shape(self, metrics):
        scores = {}
        for shape, (t_min, t_max, w_min, w_max, b_min, b_max) in self.shape_definitions.items():
            t_score = self._get_score(metrics['thickness_ratio'], t_min, t_max)
            w_score = self._get_score(metrics['width_ratio'], w_min, w_max)
            b_score = self._get_score(metrics['bow_prominence'], b_min, b_max)
            scores[shape] = np.sqrt(t_score * w_score * b_score)
        total_score = sum(scores.values())
        if total_score > 0:
            scores = {shape: round(100 * (score / total_score), 2) for shape, score in scores.items()}
        dominant_shape = max(scores, key=scores.get)
        return dominant_shape, scores

    def _get_score(self, value, min_val, max_val):
        if min_val <= value <= max_val:
            return 1.0
        distance_out = abs(value - min_val) if value < min_val else abs(value - max_val)
        return max(0.0, 1.0 - distance_out / (max_val - min_val))

import cv2
import dlib
from scipy.spatial import distance
from imutils import face_utils
import numpy as np

class EyeShapeAnalyzer:
    def __init__(self, model_path):
        """
        Initialize the EyeShapeAnalyzer with a dlib facial landmark predictor model.
        """
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(model_path)
        self.LEFT_EYE = list(range(36, 42))
        self.RIGHT_EYE = list(range(42, 48))

    def analyze(self, image):
        """
        Analyze the given image and compute a single decision for both eyes.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.detector(gray, 0)
        results = []

        for face in faces:
            shape = self.predictor(gray, face)
            shape = face_utils.shape_to_np(shape)

            eye_results = []

            for eye_points, side in [(shape[self.LEFT_EYE], 'left'), (shape[self.RIGHT_EYE], 'right')]:
                # Extract eye region and compute metrics
                eye_region = self.extract_eye_region(image, eye_points)
                metrics = self.get_eye_shape_metrics(eye_points)
                edge_features = self.analyze_edge_features(eye_region)
                size = self.get_eye_size(eye_points)
                color = self.get_eye_color(image, eye_points)

                # Determine probabilities and dominant shape
                probabilities = self.calculate_shape_probability(metrics, edge_features)
                dominant_shape = self.determine_dominant_shape(probabilities)

                # Append individual eye results
                eye_results.append({
                    'side': side,
                    'dominant_shape': dominant_shape,
                    'probabilities': probabilities,
                    'metrics': metrics,
                    'size': size,
                    'color': color,
                    'edge_features': edge_features
                })

            # Compute final decision based on both eyes
            final_decision = self.combine_eye_results(eye_results)
            results.append({
                'eyes': eye_results,
                'final_decision': final_decision
            })
        return results

    def get_eye_shape_metrics(self, eye_points):
        """
        Compute metrics like eye aspect ratio for shape analysis.
        """
        aspect_ratio = self.get_eye_aspect_ratio(eye_points)
        return {'aspect_ratio': aspect_ratio}

    def get_eye_aspect_ratio(self, eye_points):
        """
        Compute the eye aspect ratio (EAR) to help determine eye shape.
        """
        A = distance.euclidean(eye_points[1], eye_points[5])
        B = distance.euclidean(eye_points[2], eye_points[4])
        C = distance.euclidean(eye_points[0], eye_points[3])
        return (A + B) / (2.0 * C)

    def get_eye_size(self, eye_points):
        """
        Calculate the size (area) of the eye using the convex hull.
        """
        hull = cv2.convexHull(eye_points)
        area = cv2.contourArea(hull)
        return area

    def get_eye_color(self, image, eye_points):
        """
        Determine the eye color by analyzing the dominant hue in the eye region.
        """
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        hull = cv2.convexHull(eye_points)
        cv2.fillConvexPoly(mask, hull, 255)

        eye_region = cv2.bitwise_and(image, image, mask=mask)
        hsv = cv2.cvtColor(eye_region, cv2.COLOR_BGR2HSV)

        hue_values = hsv[:, :, 0][mask == 255]
        if len(hue_values) == 0:
            return "Unknown"

        hue_histogram = np.histogram(hue_values, bins=180, range=(0, 180))[0]
        dominant_hue = np.argmax(hue_histogram)

        if 20 < dominant_hue < 35:
            return "Brown"
        elif 35 <= dominant_hue < 85:
            return "Green"
        elif 85 <= dominant_hue < 140:
            return "Blue"
        else:
            return "Other"

    def calculate_shape_probability(self, metrics, edge_features):
        """
        Calculate probabilities for eye shapes based on metrics and edge features.
        """
        aspect_ratio = metrics['aspect_ratio']
        curvature = edge_features['curvature']
        edge_density = edge_features['edge_density']
        probabilities = {}

        # Combine heuristics for shape determination
        if aspect_ratio < 0.25 and curvature > 0.5:
            probabilities = {'Round': 60, 'Almond': 20, 'Hooded': 10, 'Monolid': 10}
        elif 0.25 <= aspect_ratio < 0.35 and curvature < 0.5 and edge_density > 0.4:
            probabilities = {'Round': 20, 'Almond': 50, 'Hooded': 20, 'Monolid': 10}
        elif 0.35 <= aspect_ratio < 0.45 and edge_density < 0.3:
            probabilities = {'Round': 10, 'Almond': 30, 'Hooded': 50, 'Monolid': 10}
        else:
            probabilities = {'Round': 5, 'Almond': 15, 'Hooded': 30, 'Monolid': 50}

        # Normalize probabilities
        total = sum(probabilities.values())
        probabilities = {k: v / total * 100 for k, v in probabilities.items()}

        return probabilities

    def determine_dominant_shape(self, probabilities):
        """
        Determine the dominant eye shape based on calculated probabilities.
        """
        return max(probabilities.items(), key=lambda x: x[1])[0]

    def analyze_edge_features(self, eye_region):
        """
        Analyze edges in the eye region using Canny edge detection.
        """
        gray_eye = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray_eye, 50, 150)

        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        curvature = 0
        for contour in contours:
            if len(contour) >= 5:
                ellipse = cv2.fitEllipse(contour)
                curvature += ellipse[1][0] / ellipse[1][1]

        curvature = curvature / len(contours) if len(contours) > 0 else 0
        return {'curvature': curvature, 'edge_density': edge_density}

    def extract_eye_region(self, image, eye_points):
        """
        Extract the region of interest (ROI) for the eye.
        """
        x, y, w, h = cv2.boundingRect(eye_points)
        eye_region = image[y:y+h, x:x+w]
        return eye_region

    

    def combine_eye_results(self, eye_results):
        """
        Combine results from both eyes to make a single decision for size, shape, and color.
        """
        combined_probabilities = {}
        combined_metrics = {}
        total_size = 0
        color_votes = {}
        eye_sizes = []

        for eye in eye_results:
            # Combine probabilities
            for shape, prob in eye['probabilities'].items():
                combined_probabilities[shape] = combined_probabilities.get(shape, 0) + prob

            # Combine metrics
            for metric, value in eye['metrics'].items():
                combined_metrics[metric] = combined_metrics.get(metric, 0) + value

            # Combine size
            total_size += eye['size']
            eye_sizes.append(eye['size'])

            # Count color votes
            color = eye['color']
            if color != "Other":
                color_votes[color] = color_votes.get(color, 0) + 1

        # Average probabilities and metrics
        num_eyes = len(eye_results)
        combined_probabilities = {k: v / num_eyes for k, v in combined_probabilities.items()}
        combined_metrics = {k: v / num_eyes for k, v in combined_metrics.items()}
        average_size = total_size / num_eyes

        # Determine overall dominant shape
        dominant_shape = max(combined_probabilities.items(), key=lambda x: x[1])[0]

        # Determine overall eye color (majority vote or fallback)
        if color_votes:
            dominant_color = max(color_votes.items(), key=lambda x: x[1])[0]
        else:
            dominant_color = "Unknown"

        # Determine eye size classification
        size_thresholds = {"small": 1000, "medium": 3000}  # Example thresholds, adjust as needed
        size_labels = []

        for size in eye_sizes:
            if size <= size_thresholds["small"]:
                size_labels.append("small")
            elif size <= size_thresholds["medium"]:
                size_labels.append("medium")
            else:
                size_labels.append("large")

        # Final size decision: Pick the more prominent size category
        size_count = {label: size_labels.count(label) for label in set(size_labels)}
        final_size = max(size_count.items(), key=lambda x: x[1])[0]

        return {
            'dominant_shape': dominant_shape,
            'combined_probabilities': combined_probabilities,
            'average_metrics': combined_metrics,
            'average_size': final_size,  # Return size category, not raw value
            'dominant_color': dominant_color
        }


# Initialize Analyzers
lip_analyzer = LipShapeAnalyzer('content/sample_data/shape_predictor_68_face_landmarks.dat')
eye_analyzer = EyeShapeAnalyzer('content/sample_data/shape_predictor_68_face_landmarks.dat')

def validate_input(data):
    required_fields = ['Skin_Tone', 'Skin_Color', 'Dress_Type', 'Occasion', 'Lip_Shape']
    
    # Check if all required fields are present
    for field in required_fields:
        if field not in data:
            return False, f"Missing required field: {field}"
    
    # Validate Skin_Tone
    valid_skin_tones = ['Fair', 'Medium', 'Olive', 'Dark']
    if data['Skin_Tone'] not in valid_skin_tones:
        return False, f"Invalid Skin_Tone. Must be one of {valid_skin_tones}"
    
    # Validate Skin_Color
    valid_skin_colors = ['Cool', 'Warm', 'Neutral']
    if data['Skin_Color'] not in valid_skin_colors:
        return False, f"Invalid Skin_Color. Must be one of {valid_skin_colors}"
    
    # Validate Dress_Type
    valid_dress_types = ['Casual', 'Formal', 'Party', 'Traditional']
    if data['Dress_Type'] not in valid_dress_types:
        return False, f"Invalid Dress_Type. Must be one of {valid_dress_types}"
    
    # Validate Occasion
    valid_occasions = ['Wedding', 'Office', 'Birthday', 'Daily Wear', 'Date Night']
    if data['Occasion'] not in valid_occasions:
        return False, f"Invalid Occasion. Must be one of {valid_occasions}"
    
    # Validate Lip_Shape
    valid_lip_shapes = ['Thin', 'Full', 'Round', 'Heart', 'Bow']
    if data['Lip_Shape'] not in valid_lip_shapes:
        return False, f"Invalid Lip_Shape. Must be one of {valid_lip_shapes}"
    
    return True, "Valid input"

# Endpoints
@app.route('/analyze-lips', methods=['POST'])
def analyze_lips():
    file = request.files.get('image')
    if not file:
        return jsonify({'error': 'No image uploaded'}), 400
    image = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    results = lip_analyzer.analyze(image)
    return jsonify(results)

@app.route('/analyze-eyes', methods=['POST'])
def analyze_eyes():
    file = request.files.get('image')
    if not file:
        return jsonify({'error': 'No image uploaded'}), 400
    image = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    results = eye_analyzer.analyze(image)
    return jsonify(results)

@app.route('/predict_liner', methods=['POST'])
def predict():
    """
    Endpoint to predict eyeliner style based on Eye Shape, Eye Color, and Eye Size.
    """
    # Parse input JSON
    data = request.get_json()
    eye_shape = data.get("Eye Shape")
    eye_color = data.get("Eye Color")
    eye_size = data.get("Eye Size")

    # Check if all inputs are provided
    if not all([eye_shape, eye_color, eye_size]):
        return jsonify({"error": "Please provide Eye Shape, Eye Color, and Eye Size"}), 400

    # Encode inputs using the saved encoders
    try:
        encoded_shape = feature_encoders["Eye Shape"].transform([eye_shape])[0]
        encoded_color = feature_encoders["Eye Color"].transform([eye_color])[0]
        encoded_size = feature_encoders["Eye Size"].transform([eye_size])[0]
    except ValueError as e:
        return jsonify({"error": f"Invalid input: {str(e)}"}), 400

    # Create a DataFrame for prediction
    input_data = pd.DataFrame([[encoded_shape, encoded_color, encoded_size]],
                              columns=["Eye Shape", "Eye Color", "Eye Size"])

    # Make prediction
    prediction = model.predict(input_data)
    predicted_eyeliner = target_encoder.inverse_transform(prediction)

    # Return the result
    return jsonify({"Predicted Eyeliner Style": predicted_eyeliner[0]})

@app.route('/predict_color', methods=['POST'])
def predictLip():
    """Endpoint to predict lip color"""
    if lip_model is None or lip_encoders is None or lip_target_encoder is None:
        return jsonify({
            'status': 'error',
            'message': 'Model not loaded properly'
        }), 503

    try:
        # Get input data
        data = request.get_json()
        
        # Validate input
        is_valid, message = validate_input(data)
        if not is_valid:
            return jsonify({
                'status': 'error',
                'message': message
            }), 400
        
        # Encode features
        encoded_features = []
        for feature, encoder in lip_encoders.items():
            encoded_features.append(encoder.transform([data[feature]])[0])
        
        # Make prediction
        prediction = lip_model.predict([encoded_features])
        predicted_lip_color = lip_target_encoder.inverse_transform(prediction)[0]
        
        # Get prediction probability if model supports it
        probabilities = None
        if hasattr(model, 'predict_proba'):
            proba = lip_model.predict_proba([encoded_features])[0]
            class_labels = lip_target_encoder.inverse_transform(range(len(proba)))
            probabilities = {label: float(prob) for label, prob in zip(class_labels, proba)}
        
        response = {
            'status': 'success',
            'predicted_lip_color': predicted_lip_color,
            'input_features': data
        }
        
        if probabilities:
            response['probabilities'] = probabilities
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Prediction error: {str(e)}'
        }), 500



if __name__ == '__main__':
    app.run(debug=True)
