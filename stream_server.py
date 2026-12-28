import asyncio
import cv2
import firebase_admin
from firebase_admin import credentials, firestore
# Add these to your imports at the top
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack, RTCConfiguration, RTCIceServer
from av import VideoFrame

# 1. Initialize Firebase with your downloaded key
cred = credentials.Certificate("serviceAccountKey.json")
firebase_admin.initialize_app(cred)
db = firestore.client()

class CameraStreamTrack(VideoStreamTrack):
    def __init__(self):
        super().__init__()
        # REMOVE: self.cap = cv2.VideoCapture(0)
        self.current_frame = None

    # New method to receive frames from the Interface
    def update_frame(self, frame):
        self.current_frame = frame

    async def recv(self):
        pts, time_base = await self.next_timestamp()
        
        # Wait until we actually have a frame from the interface
        while self.current_frame is None:
            await asyncio.sleep(0.01)

        # Use the frame provided by the VideoWorker
        frame = self.current_frame
        
        # WebRTC prefers RGB; OpenCV uses BGR
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        video_frame = VideoFrame.from_ndarray(rgb_frame, format="rgb24")
        video_frame.pts = pts
        video_frame.time_base = time_base
        return video_frame

# Global reference so the Interface can find it
video_track = CameraStreamTrack()

async def run_bridge():
    ice_server = RTCIceServer(urls=["stun:stun.l.google.com:19302"])
    
    config = RTCConfiguration(iceServers=[ice_server])
    
    pc = RTCPeerConnection(configuration=config)

    pc.addTrack(video_track) # Use the global instance

    pc.addTrack(CameraStreamTrack())

    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)

    room_ref = db.collection('rooms').document('incubator_1')
    room_ref.set({
        'offer': {'type': pc.localDescription.type, 'sdp': pc.localDescription.sdp}
    })
    
    print("🚀 Offer sent to Firebase. Open the Flutter app now...")

    while True:
        doc = room_ref.get().to_dict()
        if doc and 'answer' in doc:
            answer = RTCSessionDescription(
                sdp=doc['answer']['sdp'], 
                type=doc['answer']['type']
            )
            await pc.setRemoteDescription(answer)
            print("✅ Connection established! Streaming...")
            break
        await asyncio.sleep(1)

    await asyncio.sleep(3600) 

if __name__ == "__main__":
    asyncio.run(run_bridge())