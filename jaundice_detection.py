import cv2
import numpy as np
import streamlit as st
import threading
import time

try:
    from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
    HAVE_WRTC = True
except Exception:
    HAVE_WRTC = False