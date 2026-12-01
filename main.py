import sys
import time
from fastapi import FastAPI, HTTPException
from fastapi import Request
import uvicorn
import httpx
import pandas as pd
from datetime import datetime
import os
from pylsl import StreamInfo, StreamOutlet
from src.signal_recording import SignalRecorder
import asyncio
from starlette.datastructures import State
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()]
)

# Python version 3.12.6

outlet = None  # Forse non ce n'è bisogno

def translate_label(int_value: int) -> str:
    if int_value == 1:
        return "concitato"  # excited
    if int_value == 2:
        return "rilassato"  # relaxed
    if int_value == 3:
        return "triste"  # sad
    if int_value == 4:
        return "arrabbiato"  # angry
    return "neutrale"

app=FastAPI()
app.state = State()

@app.post("/registration")
async def receive_message(request: Request):
    data = await request.json()
    app.state.task = asyncio.create_task(signal_recorder.eeg_recording())
    logger.info("Started recording EEG signals asynchronously.")


    logger.info(f"Received data from user_id: {data["id"]}")
    app.state.user_id = data["id"]

    df = pd.DataFrame([data])
    now = time.time()
    df['date'] = now
    app.state.time = now

    file_path = 'Users.xlsx'
    sheet_name = 'Sheet1'
    logger.info(f"Saving data in {file_path}.")
    if os.path.exists(file_path):
        existing_df = pd.read_excel(file_path, sheet_name=sheet_name)
    else:
        existing_df = pd.DataFrame()

    updated_df = pd.concat([existing_df, df], ignore_index=True)

    updated_df.to_excel('Users.xlsx')
    marker = "Start Experiment"
    marker_timestamp = time.time()
    outlet.push_sample([marker, str(marker_timestamp)])


@app.post("/chat")
async def receive_message_from_chat(request: Request):
    data = await request.json()
    marker = "Send message"
    message_received_timestamp = time.time()
    user_id = getattr(app.state, "user_id")
    logger.info(f"Received data form user: {user_id}.")
    task = getattr(app.state, "task")
    outlet.push_sample([marker, str(message_received_timestamp)])
    # waiting for 5 seconds for single epoch
    while time.time() - getattr(app.state, "time") < 5.1:
        pass
    logger.info("Pausing the EEG recording.")
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        logger.info("EEG recording paused.")
    # signal_recorder.control = False
    # print(signal_recorder.eeg)
    marker = "Stop recording"
    marker_timestamp = time.time()
    outlet.push_sample([marker, str(marker_timestamp)])
    signal_recorder.generate_raw()
    logger.info(f"Number of employed epochs:{len(signal_recorder.epochs)}")

    #from here by serialising and de-serialising numpy arrays can be all transmitted to the server
    signal_recorder.emotion_prediction()
    signal_recorder.computing_labels()

    # quadrant, eeg = rl.eeg_recording()
    # label 1 : excited, label 2: relaxed, label 3: sad, label 4: angry, label 5: neutral
    label = translate_label(signal_recorder.prevalent_label())
    label_timestamp = time.time()
    logger.info(f"Translated label: {label}.")

    query = {"user_id": user_id, "user": data["user"], "user_timestamp": message_received_timestamp, "label": label, "label_timestamp": label_timestamp}
    logger.info("Requesting the chat model at http://192.168.10.4:8001/chat with timeout 30.")
    timeout = httpx.Timeout(30.0)
    response = httpx.post("http://192.168.10.4:8001/chat", json=query, timeout=timeout)
    logger.info("Response received.")

    app.state.task = asyncio.create_task(signal_recorder.eeg_recording())
    logger.info("Started recording EEG signals asynchronously.")
    app.state.time = time.time()

    marker = "Message received and EEG recording started"
    marker_timestamp = time.time()
    outlet.push_sample([marker, str(marker_timestamp)])
    return response.json()

@app.post("/close")
async def closing_session(request: Request):
    data = await request.json()
    marker = "Closing session"
    marker_timestamp = time.time()
    user_id = getattr(app.state, "user_id")
    if user_id == data["id"]:
        logger.info(f"Received form user: {user_id} closing session.")
    else:
        logger.error(f"Mismatch: {user_id} not {data["id"]}, closing session.")
        raise HTTPException(status_code=404)

    task = getattr(app.state, "task")
    outlet.push_sample([marker, str(marker_timestamp)])
    # waiting for 20 seconds to obtain the last 4 epochs
    while time.time() - marker_timestamp < 20.0:
        pass
    logger.info("Closing the EEG recording.")
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        logger.info("EEG recording closed.")

    marker = "Stop recording"
    marker_timestamp = time.time()
    outlet.push_sample([marker, str(marker_timestamp)])
    signal_recorder.generate_raw()
    logger.info(f"Number of employed epochs:{len(signal_recorder.epochs)}")

    # from here by serialising and de-serialising numpy arrays can be all transmitted to the server
    signal_recorder.emotion_prediction()
    signal_recorder.computing_labels()

    # quadrant, eeg = rl.eeg_recording()
    # label 1 : excited, label 2: relaxed, label 3: sad, label 4: angry, label 5: neutral
    label = translate_label(signal_recorder.prevalent_label())
    label_timestamp = time.time()
    logger.info(f"Translated last label: {label}.")
    query = {"user_id": user_id, "label": label, "label_timestamp": label_timestamp}
    logger.info("Requesting the chat model to close session at http://192.168.10.4:8001/close.")
    response = httpx.post("http://192.168.10.4:8001/close", json=query)
    logger.info("Response received.")

    marker = "Session closed"
    marker_timestamp = time.time()
    outlet.push_sample([marker, str(marker_timestamp)])
    return response.json()


if __name__ == '__main__':
    # It communicates with LabStreamerLayer to record the marker
    logger.info("Creating Streams for markers.")
    info = StreamInfo("MyMarkerStream", "Markers", 2, 0, "string", "myuidw43536")
    outlet = StreamOutlet(info)
    logger.info("Creating signal recorder.")
    signal_recorder = SignalRecorder()
    # outlet.push_sample([marker])

    logger.info("Starting service at 127.0.0.1:8001.")
    uvicorn.run(app, host='127.0.0.1', port=8001)
