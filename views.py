from django.http import JsonResponse
from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User
from django.contrib import messages
import requests
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_squared_error, accuracy_score, r2_score
from datetime import datetime, timedelta
import pytz
import json

import urllib
from transformers import pipeline 

# ------------------------------------------------------------
# API CONFIG
# ------------------------------------------------------------
API_KEY = '5a281c3484139541f0789577b15797e0'
BASE_URL = 'https://api.openweathermap.org/data/2.5/'

# ------------------------------------------------------------
# FETCH CURRENT WEATHER
# ------------------------------------------------------------
def get_current_weather(city):
    try:
        url = f"{BASE_URL}weather?q={city}&appid={API_KEY}&units=metric"
        response = requests.get(url)
        data = response.json()
        if response.status_code != 200 or 'main' not in data:
            return None
        return {
            'city': data['name'],
            'current_temp': round(data['main']['temp']),
            'feels_like': round(data['main']['feels_like']),
            'temp_min': round(data['main']['temp_min']),
            'temp_max': round(data['main']['temp_max']),
            'humidity': round(data['main']['humidity']),
            'country': data['sys']['country'],
            'wind_gust_speed': data['wind'].get('gust', 0),
            'wind_speed': data['wind']['speed'],
            'pressure': data['main']['pressure'],
            'clouds': data['clouds']['all'],
            'visibility': data.get('visibility', 0),
            'description': data['weather'][0]['description']
        }
    except Exception as e:
        print("Weather API error:", e)
        return None

# ------------------------------------------------------------
# DATA HANDLING & MODEL TRAINING
# ------------------------------------------------------------
def read_historical_data(filename):
    df = pd.read_csv(filename).dropna().drop_duplicates()
    return df

def prepare_data(data):
    le = LabelEncoder()
    data['WindGustDir'] = le.fit_transform(data['WindGustDir'])
    X = data[['MinTemp', 'MaxTemp', 'WindGustDir', 'WindGustSpeed', 'Humidity', 'Pressure', 'Temp']]
    y = data['RainTomorrow'] if 'RainTomorrow' in data.columns else None
    return X, y, le

def train_rain_model(X, y):
    y = y.map({'Yes': 1, 'No': 0})
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print("Rain Model Accuracy:", accuracy_score(y_test, model.predict(X_test)))
    return model

def prepare_regression_data(data, feature):
    X, y = [], []
    for i in range(len(data) - 1):
        X.append(data[feature].iloc[i])
        y.append(data[feature].iloc[i + 1])
    return np.array(X).reshape(-1, 1), np.array(y)

def train_regression_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print("Regression R2:", r2_score(y_test, model.predict(X_test)))
    return model

def predict_future(model, current_value):
    predictions = [current_value]
    for _ in range(5):
        next_value = model.predict(np.array(predictions[-1]).reshape(1, -1))
        predictions.append(next_value[0])
    return predictions[1:]

# ------------------------------------------------------------
# MAIN WEATHER VIEW
# ------------------------------------------------------------
def weather_view(request):
    if request.method == 'POST':
        city = request.POST.get('city')
        current_weather = get_current_weather(city)
        if not current_weather:
            return render(request, 'weather.html', {'error': 'City not found.'})

        csv_path = os.path.join('C:\\Users\\HK\\Desktop\\weatherpredicter\\weatherProject\\weather - Copy.csv')
        historical_data = read_historical_data(csv_path)
        X, y, le = prepare_data(historical_data)
        rain_model = train_rain_model(X, y)

        # Wind direction conversion
        wind_deg = current_weather['wind_gust_speed'] % 360
        compass_points = [
            ("N", 0, 11.25), ("NNE", 11.25, 33.75), ("NE", 33.75, 56.25),
            ("ENE", 56.25, 78.75), ("E", 78.75, 101.25), ("ESE", 101.25, 123.75),
            ("SE", 123.75, 146.25), ("SSE", 146.25, 168.75), ("S", 168.75, 191.25),
            ("SSW", 191.25, 213.75), ("SW", 213.75, 236.25), ("WSW", 236.25, 258.75),
            ("W", 258.75, 281.25), ("WNW", 281.25, 303.75), ("NW", 303.75, 326.25),
            ("NNW", 326.25, 348.75)
        ]
        compass_direction = next((p for p, s, e in compass_points if s <= wind_deg < e), "N")
        compass_direction_encoded = le.transform([compass_direction])[0] if compass_direction in le.classes_ else -1

        current_df = pd.DataFrame([{
            'MinTemp': current_weather['temp_min'],
            'MaxTemp': current_weather['temp_max'],
            'WindGustDir': compass_direction_encoded,
            'WindGustSpeed': current_weather['wind_gust_speed'],
            'Humidity': current_weather['humidity'],
            'Pressure': current_weather['pressure'],
            'Temp': current_weather['current_temp'],
        }])

        rain_prediction = rain_model.predict(current_df)[0]
        X_temp, y_temp = prepare_regression_data(historical_data, 'Temp')
        X_hum, y_hum = prepare_regression_data(historical_data, 'Humidity')
        temp_model = train_regression_model(X_temp, y_temp)
        hum_model = train_regression_model(X_hum, y_hum)

        future_temp = predict_future(temp_model, current_weather['temp_min'])
        future_humidity = predict_future(hum_model, current_weather['humidity'])

        kolkata_timezone = pytz.timezone('Asia/Kolkata')
        current_time = datetime.now(kolkata_timezone)
        next_hour = current_time.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        future_times = [next_hour + timedelta(hours=i) for i in range(5)]

        context = {
            'city': current_weather['city'],
            'country': current_weather['country'],
            'current_weather': current_weather['current_temp'],
            'MinTemp': current_weather['temp_min'],
            'MaxTemp': current_weather['temp_max'],
            'feels_like': current_weather['feels_like'],
            'humidity': current_weather['humidity'],
            'clouds': current_weather['clouds'],
            'description': current_weather['description'],
            'wind': current_weather['wind_speed'],
            'pressure': current_weather['pressure'],
            'visibility': current_weather['visibility'],
            'rain_prediction': "Yes" if rain_prediction == 1 else "No",
            'time_data': zip(future_times, future_temp, future_humidity),
        }
        context = {
    'city': current_weather['city'],
    'country': current_weather['country'],
    'current_temp': current_weather['current_temp'],  # ✅ renamed
    'MinTemp': current_weather['temp_min'],
    'MaxTemp': current_weather['temp_max'],
    'feels_like': current_weather['feels_like'],
    'humidity': current_weather['humidity'],
    'clouds': current_weather['clouds'],
    'description': current_weather['description'],
    'wind': current_weather['wind_speed'],
    'pressure': current_weather['pressure'],
    'visibility': current_weather['visibility'],
    'rain_prediction': "Yes" if rain_prediction == 1 else "No",
    'time': datetime.now(pytz.timezone('Asia/Kolkata')).strftime("%I:%M %p"),
    # Forecast Data
    'time1': future_times[0].strftime("%I:%M %p"),
    'temp1': round(future_temp[0]),
    'hum1': round(future_humidity[0]),
    'time2': future_times[1].strftime("%I:%M %p"),
    'temp2': round(future_temp[1]),
    'hum2': round(future_humidity[1]),
    'time3': future_times[2].strftime("%I:%M %p"),
    'temp3': round(future_temp[2]),
    'hum3': round(future_humidity[2]),
    'time4': future_times[3].strftime("%I:%M %p"),
    'temp4': round(future_temp[3]),
    'hum4': round(future_humidity[3]),
    'time5': future_times[4].strftime("%I:%M %p"),
    'temp5': round(future_temp[4]),
    'hum5': round(future_humidity[4]),
}
        return render(request, 'weather.html', context)
    return render(request, 'weather.html')

# ------------------------------------------------------------
# STATIC PAGES
# ------------------------------------------------------------
def home(request):
    return render(request, 'mainweather.html')

def about(request):
    return render(request, 'about.html')

def services(request):
    return render(request, 'weather.html')

# ------------------------------------------------------------
# AIR INDEX
# ------------------------------------------------------------



def air_index(request):
    city = None
    error = None
    air_index = None
    desc = None
    aqi_color = None
    aqi_position = 0
    pollutants = {}

    if request.method == "POST":
        city = request.POST.get("city")

        try:
            # ---------- GEO CODING ----------
            geo_url = f"http://api.openweathermap.org/geo/1.0/direct?q={city}&limit=1&appid={API_KEY}"
            geo_res = requests.get(geo_url).json()

            if not geo_res:
                error = "City not found"
            else:
                lat = geo_res[0]["lat"]
                lon = geo_res[0]["lon"]

                # ---------- AIR POLLUTION API ----------
                air_url = f"http://api.openweathermap.org/data/2.5/air_pollution?lat={lat}&lon={lon}&appid={API_KEY}"
                air_res = requests.get(air_url).json()

                ow_aqi = air_res["list"][0]["main"]["aqi"]
                pollutants = air_res["list"][0]["components"]

                # ---------- AQI CONVERSION (1–5 → 0–500) ----------
                aqi_map = {
                    1: (25, "Good", "#2ecc71"),
                    2: (75, "Moderate", "#f1c40f"),
                    3: (125, "Unhealthy (Sensitive)", "#e67e22"),
                    4: (175, "Unhealthy", "#e74c3c"),
                    5: (250, "Very Unhealthy", "#8e44ad"),
                }

                air_index, desc, aqi_color = aqi_map.get(
                    ow_aqi, (0, "Unknown", "#999")
                )

                aqi_position = min((air_index / 500) * 100, 100)

        except Exception as e:
            error = "Unable to fetch AQI data"

    return render(request, "airindex.html", {
        "city": city,
        "air_index": air_index,
        "desc": desc,
        "aqi_color": aqi_color,
        "aqi_position": aqi_position,
        "pollutants": pollutants,
        "error": error,
    })

# ------------------------------------------------------------
# AUTH VIEWS
# ------------------------------------------------------------
def login_register(request):
    return render(request, 'logins.html')

def signup(request):
    if request.method == "POST":
        username = request.POST['username']
        password = request.POST['password']
        full_name = request.POST['full_name']

        if User.objects.filter(username=username).exists():
            messages.error(request, "Username already exists!")
        else:
            user = User.objects.create_user(username=username, password=password, first_name=full_name)
            user.save()
            messages.success(request, "Account created successfully! Please log in.")
        return redirect('login_register')
    return render(request, 'logins.html')

def login_view(request):
    if request.method == "POST":
        username = request.POST['username']
        password = request.POST['password']
        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            messages.success(request, f"Welcome, {username}!")
            return redirect('home')
        else:
            messages.error(request, "Invalid username or password.")
            return redirect('login_register')
    return render(request, 'logins.html')

def logout_view(request):
    logout(request)
    messages.success(request, "You have been logged out successfully.")
    return redirect('login_register')


# ===== FRONTEND PAGE =====
def chat_page(request):
    return render(request, "chatbot.html")


# ===== MAIN CHATBOT API =====
def chatbot_api(request):
    msg = request.GET.get("msg", "").lower().strip()
    # ================= WEATHER =================
    if "weather" in msg:
        city = msg.replace("weather", "").replace("in", "").strip()

        if city == "":
            return JsonResponse({"reply": "🌍 Please enter a city. Example: weather Mumbai"})

        api_key = "5a281c3484139541f0789577b15797e0"
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"

        try:
            data = requests.get(url, timeout=5).json()
        except:
            return JsonResponse({"reply": "⚠️ Internet or API issue. Try again!"})

        if data.get("cod") != 200:
            return JsonResponse({"reply": "⚠️ City not found. Try again!"})

        temp = data["main"]["temp"]
        condition = data["weather"][0]["description"].title()

        reply = f"🌦 Weather in {city.title()}:\n🌡 {temp}°C, {condition}"
        return JsonResponse({"reply": reply})
 
 # ================= CROP SUGGESTION =================
    if "crop" in msg or "suggest" in msg:
        import re
        
        # remove useless words
        city = re.sub(r"\b(crop|suggest|in|for|at|what|which|grow|should)\b", "", msg, flags=re.I)
        city = city.strip().title()

        if city == "":
            return JsonResponse({"reply": "🌍 Tell a location. Example: crop in Delhi"})
    
        api_key = "5a281c3484139541f0789577b15797e0"
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"

        try:
            data = requests.get(url, timeout=5).json()
        except:
            return JsonResponse({"reply": "⚠️ Internet problem. Try again!"})

        # check invalid city
        if data.get("cod") != 200:
            return JsonResponse({"reply": "⚠️ Location not found. Try another city!"})

        temp = round(data["main"]["temp"], 1)
        humidity = data["main"]["humidity"]

        # temperature-based crop logic
        if temp < 15:
            crops = ["Barley", "Mustard", "Peas", "Carrot"]
        elif 15 <= temp < 25:
            crops = ["Wheat", "Gram", "Sunflower", "Potato"]
        elif 25 <= temp < 35:
            crops = ["Rice", "Sugarcane", "Cotton", "Maize"]
        else:
            crops = ["Millets", "Sorghum", "Groundnut", "Sesame"]

        # 💧 humidity refinement
        if humidity > 70:
            crops.append("Banana")
        elif humidity < 40:
            crops.append("Bajra")

        # convert list to string
        final_crops = ", ".join(crops)

        reply = (
            f"🌾 Best crops for {city.title()}:\n"
            f"🌡 Temp: {temp}°C | 💧 Humidity: {humidity}%\n"
            f"👉 {final_crops}"
        )
        return JsonResponse({"reply": reply})
    
    return JsonResponse({
        "reply": "🤖 Ask me anything related to weather or crops.\n"
                 "🌦 Example: weather in Bangalore\n"
                 "🌾 Example: crop suggestion for Jaipur\n"
                
    })
from .utils import generate_weather_pdf

def get_crop_advice(temp, humidity):
    # Simple logic based on temperature and humidity, similar to chatbot_api
    crops = []
    if temp < 15:
        crops = ["Barley", "Mustard", "Peas", "Carrot"]
    elif 15 <= temp < 25:
        crops = ["Wheat", "Gram", "Sunflower", "Potato"]
    elif 25 <= temp < 35:
        crops = ["Rice", "Sugarcane", "Cotton", "Maize"]
    else:
        crops = ["Millets", "Sorghum", "Groundnut", "Sesame"]

    if humidity > 70:
        crops.append("Banana")
    elif humidity < 40:
        crops.append("Bajra")
    return ", ".join(crops)

def download_weather_report(request):
    if request.method == "POST":
        city = request.POST.get("city")

        if not city:
            city = "Indore"

        weather = get_current_weather(city)

        if not weather:
            return redirect("home")

        crops = get_crop_advice(
            weather["current_temp"],
            weather["humidity"]
        )

        data = {
            "location": weather["city"],
            "temp": weather["current_temp"],
            "humidity": weather["humidity"],
            "condition": weather["description"],
            "aqi": "N/A",  # optional – can add later
            "crops": crops,
        }

        return generate_weather_pdf(data)
