from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from django.http import HttpResponse
from datetime import date

def generate_weather_pdf(data):
    response = HttpResponse(content_type='application/pdf')
    response['Content-Disposition'] = 'attachment; filename="weather_report.pdf"'

    c = canvas.Canvas(response, pagesize=A4)
    width, height = A4

    # Title
    c.setFont("Helvetica-Bold", 18)
    c.drawCentredString(width / 2, height - 50, "Weather & Crop Report")

    # Date
    c.setFont("Helvetica", 11)
    c.drawString(50, height - 90, f"Date: {date.today()}")

    y = height - 130
    c.setFont("Helvetica", 12)

    report_data = [
        f"Location: {data['location']}",
        f"Temperature: {data['temp']} °C",
        f"Humidity: {data['humidity']} %",
        f"Weather: {data['condition']}",
        f"AQI: {data['aqi']}",
        "",
        "Recommended Crops:",
        ", ".join(data['crops'])
    ]

    for item in report_data:
        c.drawString(50, y, item)
        y -= 25

    c.showPage()
    c.save()

    return response
