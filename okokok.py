# Lab 4: Agent page
# TODO: Rename this file to fit your page. Keep the number at the front.
#
# Your chatbot again, but now the agent can call your own Python functions as tools
# (see "Giving Your Agent Tools" on Canvas).
# It should:
#   - include at least 2 data-processing functions for your API, written by you, with type
#     hints and docstrings (the agent reads these to decide when to use each tool)
#   - include at least 2 extra tools, which you may build with help from AI. Base these tools
#     on the "cool things to do" in your Dream Project Plan (see "Building Tools for Your Plan" on Canvas)
#   - leave a comment on each tool, and any other code, that AI helped you write
#   - give your tools to a Pydantic AI Agent with tools=[...]
#   - use Streamlit's chat elements, remember the conversation, and use try/except
#   - show what the agent did: which tools it called, and a display of their results
#     (see "Displaying What the Agent Does" on Canvas)

import requests
import streamlit as st
from pydantic_ai import Agent
import math
import pandas as pd
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider


# Your tools go here (You must define your tools before your agent!):

API_URL = "https://api.citybik.es/v2/networks/citi-bike-nyc"

# AI-assisted helper: retrieve and clean the same data as Lab 3.
def get_station_data() -> list:
    response = requests.get(API_URL, timeout=20)
    response.raise_for_status()
    stations = response.json()["network"]["stations"]
    records = []
    for station in stations:
        bikes = station.get("free_bikes")
        docks = station.get("empty_slots")
        if not isinstance(bikes, int) or not isinstance(docks, int):
            continue
        if bikes < 0 or docks < 0 or bikes + docks == 0:
            continue
        lat = station.get("latitude")
        lon = station.get("longitude")
        if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        records.append({"Station": station.get("name") or "Unnamed station", "Bikes": bikes,
                        "Empty Docks": docks, "Capacity": bikes + docks,
                        "Percent Full": 100 * bikes / (bikes + docks),
                        "lat": lat, "lon": lon})
    return records

# AI-assisted helper: find an exact station or a unique partial match.
def find_station(stations: list, name: str) -> dict:
    name = name.strip().lower()
    matches = []
    for station in stations:
        if station["Station"].lower() == name:
            return station
        if name and name in station["Station"].lower():
            matches.append(station)
    if len(matches) == 1:
        return matches[0]
    return {}

# data-processing tool 1.
def get_station_status(station_name: str) -> dict:
    """Look up a station's available bikes, empty docks and occupancy.

    Args:
        station_name: Station name, e.g. 'W 21 St & 6 Ave'.
    """
    station = find_station(get_station_data(), station_name)
    if not station:
        return {"error": "No unique match. Enter the full station name."}
    return {"rows": [station]}

# data-processing tool 2.
def rank_stations(status: str = "low", threshold: float = 25, limit: int = 5) -> dict:
    """Find and rank stations below or above an occupancy threshold.

    Args:
        status: 'low' for low-stock or 'high' for high-stock stations.
        threshold: Occupancy percentage from 0 to 100.
        limit: Maximum number of stations to return.
    """
    if status not in ["low", "high"] or not 0 <= threshold <= 100:
        return {"error": "Use low or high and a threshold from 0 to 100."}
    selected = []
    for station in get_station_data():
        percent = station["Percent Full"]
        if status == "low" and percent < threshold:
            selected.append(station)
        elif status == "high" and percent > threshold:
            selected.append(station)
    selected.sort(key=lambda s: s["Percent Full"], reverse=(status == "high"))
    return {"rows": selected[:max(1, min(limit, 20))]}

# AI-assisted helper: distance formula reused from Lab 3.
def distance_km(first: dict, second: dict) -> float:
    lat1 = math.radians(first["lat"])
    lat2 = math.radians(second["lat"])
    dlat = lat2 - lat1
    dlon = math.radians(second["lon"] - first["lon"])
    a = math.sin(dlat / 2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon / 2)**2
    return 2 * 6371 * math.asin(min(1, math.sqrt(a)))

# AI-assisted extra tool 1.
def compare_nearby_stations(station_name: str, limit: int = 5) -> dict:
    """Compare a station's inventory with its nearest neighboring stations.

    Args:
        station_name: Name of the starting station.
        limit: Number of neighboring stations to compare.
    """
    stations = get_station_data()
    origin = find_station(stations, station_name)
    if not origin:
        return {"error": "No unique match. Enter the full station name."}
    nearby = []
    for station in stations:
        if station is not origin:
            station = station.copy()
            station["Distance (km)"] = round(distance_km(origin, station), 3)
            nearby.append(station)
    nearby.sort(key=lambda s: s["Distance (km)"])
    origin["Distance (km)"] = 0
    return {"rows": [origin] + nearby[:max(1, min(limit, 15))]}

# AI-assisted extra tool 2.
def recommend_redistribution(station_name: str, target_percent: float = 50, radius_km: float = 2) -> dict:
    """Estimate bike transfers from nearby stations above 80% occupancy.

    Args:
        station_name: Name of the station receiving bikes.
        target_percent: Desired receiver occupancy, above 0 and at most 100.
        radius_km: Maximum straight-line donor distance in kilometers.
    """
    if not 0 < target_percent <= 100 or not 0 < radius_km <= 10:
        return {"error": "Choose a valid target and radius (up to 10 km)."}
    stations = get_station_data()
    receiver = find_station(stations, station_name)
    if not receiver:
        return {"error": "No unique match. Enter the full station name."}
    needed = max(0, math.ceil(receiver["Capacity"] * target_percent / 100) - receiver["Bikes"])
    stations.sort(key=lambda s: distance_km(receiver, s))
    remaining = needed
    transfers = []
    for donor in stations:
        if remaining == 0:
            break
        distance = distance_km(receiver, donor)
        if donor is receiver or distance > radius_km or donor["Percent Full"] <= 80:
            continue
        surplus = donor["Bikes"] - math.ceil(donor["Capacity"] * 0.5)
        amount = min(remaining, surplus)
        if amount > 0:
            transfers.append({"Donor": donor["Station"], "Receiver": receiver["Station"],
                              "Distance (km)": round(distance, 3), "Bikes to Move": amount})
            remaining -= amount
    return {"Needed": needed, "Unmet need": remaining, "rows": transfers,
            "note": "Hypothetical transfers only; donors retain at least 50% occupancy."}

# Your agent goes here:

# AI-assisted agent setup and Streamlit layout.
st.title("BikeFlow: AI Operations Agent")
st.caption("Live CityBikes inventory. Redistribution estimates are not actual transfers or forecasts.")
try:
    provider = GoogleProvider(api_key=st.secrets["GOOGLE_API_KEY"])
    model = GoogleModel("gemini-3.5-flash-lite", provider=provider)
    agent = Agent(model, tools=[get_station_status, rank_stations,
                               compare_nearby_stations, recommend_redistribution],
                  instructions="You are BikeFlow's IE operations assistant. Use tools for current data. "
                  "Use rank_stations with threshold 25 for low stock and 80 for high stock by default. "
                  "Ask for full names if a match fails. Do not invent data or claim actual transfers. "
                  "Report unmet redistribution need and explain straight-line distances.")
except Exception:
    st.error("Unable to initialize Gemini. Check your API key.")
    st.stop()

# Chat interface and conversation memory

# Keep chat history and the latest tool calls/results across Streamlit reruns.
for key in ["ops_messages", "ops_history", "ops_steps", "ops_results"]:
    if key not in st.session_state:
        st.session_state[key] = []

chat, steps, results = st.tabs(["Chat", "Agent Steps", "Tool Results"])
with chat:
    with st.expander("Example questions"):
        st.write("Find five stations below 25% full. Compare nearby stations or recommend redistribution.")
    for message in st.session_state.ops_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    prompt = st.chat_input("Ask about NYC Citi Bike inventory...")
    if prompt:
        with st.chat_message("user"):
            st.write(prompt)
        st.session_state.ops_messages.append({"role": "user", "content": prompt})
        st.session_state.ops_steps = []
        st.session_state.ops_results = []
        with st.chat_message("assistant"):
            try:
                with st.spinner("Analyzing station data..."):
                    result = agent.run_sync(prompt, message_history=st.session_state.ops_history)
                st.session_state.ops_history = result.all_messages()
                # Same part_kind approach shown in Canvas.
                for message in result.new_messages():
                    for part in message.parts:
                        if part.part_kind == "tool-call":
                            st.session_state.ops_steps.append({"tool": part.tool_name, "args": part.args_as_dict()})
                        elif part.part_kind == "tool-return":
                            st.session_state.ops_results.append({"tool": part.tool_name, "result": part.content})
                answer = result.output
                st.markdown(answer)
            except Exception:
                answer = "Sorry, Gemini or the data API encountered an error. Please try again."
                st.error(answer)
            st.session_state.ops_messages.append({"role": "assistant", "content": answer})

# Display what the agent did
with steps:
    st.metric("Tool calls in latest answer", len(st.session_state.ops_steps))
    for call in st.session_state.ops_steps:
        st.write("Called", call["tool"], "with", call["args"])
    for item in st.session_state.ops_results:
        with st.expander(item["tool"] + " returned"):
            st.write(item["result"])

# Extra-credit layout: compare a table and chart side by side.
with results:
    if not st.session_state.ops_results:
        st.info("Ask a data question in Chat to see results.")
    for item in st.session_state.ops_results:
        with st.container(border=True):
            st.subheader(item["tool"])
            data = item["result"]
            if not isinstance(data, dict):
                st.write(data)
                continue
            if "error" in data:
                st.warning(data["error"])
                continue
            if "Needed" in data:
                left, right = st.columns(2)
                left.metric("Bikes needed", data["Needed"])
                right.metric("Unmet need", data["Unmet need"])
                st.caption(data["note"])
            rows = data.get("rows", [])
            if not rows:
                st.info("No matching stations or transfers.")
                continue
            df = pd.DataFrame(rows)
            left, right = st.columns(2)
            with left:
                st.dataframe(df.drop(columns=["lat", "lon"], errors="ignore"), hide_index=True)
            with right:
                if "Percent Full" in df.columns:
                    st.bar_chart(df, x="Station", y="Percent Full")
                elif "Bikes to Move" in df.columns:
                    st.bar_chart(df, x="Donor", y="Bikes to Move")
