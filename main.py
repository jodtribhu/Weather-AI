import subprocess
import requests
import geocoder
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain-groq import ChatGroq

llm = ChatOllama(
    model="llama2:7b",
    temperature=0
)
prompt = PromptTemplate.from_template(
"""
    You are an assistant that determines the best time to dry clothes outdoors based on given daily or hourly weather data.
    Today's data
    {data}
    Evaluate temperature, relative humidity, wind speed, sunshine/cloud cover, and rain probability for each hour of the day.

    Prefer periods that have:
    - Warm temperatures (25–30°C ideal)
    - Low relative humidity (<60% ideal)
    - Moderate-to-strong wind (>10 km/h)
    - No rain forecast in the drying window
    - Sunshine or clear skies when possible

    Penalize hours with:
    - High humidity (>80%)
    - Low wind (<5 km/h)
    - Low temperatures (<20°C)
    - Rain or heavy cloud cover

    Assume clothes take 4 hours to dry under ideal conditions; adjust drying time for non-ideal factors using:
    Humidity: +50% time if 70–85%, +100% if >85%
    Temperature: −20% if >30°C, +20% if 20–25°C, +50% if <20°C
    Wind: −20% if >15 km/h, +20% if <5 km/h

    Output:
    Just provide the output in human readable form and time
    Best starting hour for drying clothes
    Estimated drying time in hours
""")

def main():
    g = geocoder.ip('me')
    print(g.latlng)
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": g.latlng[0],
        "longitude": g.latlng[1],
        "current": ["temperature_2m", "wind_speed_10m", "weathercode"],
        "hourly": ["temperature_2m", "relative_humidity_2m"],
        "timezone": "auto"
    }
    response = requests.get(url, params=params)
    data = response.json()
    print(data)
    prompt_with_values=prompt.format(data=data)
    response=llm.invoke(prompt_with_values)
    print(response.content)


if __name__ == "__main__":
    main()