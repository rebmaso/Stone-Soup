from pytubefix import YouTube
from pytubefix.cli import on_progress
import os

VIDEO_FILENAME = "sample7"
VIDEO_EXTENSION = ".mp4"
VIDEO_PATH = os.path.join(os.getcwd(), VIDEO_FILENAME + VIDEO_EXTENSION)

VIDEO_URL = "https://www.youtube.com/watch?v=XjodDOzvXdA"

if not os.path.exists(VIDEO_PATH):
    yt = YouTube(
        VIDEO_URL,
        on_progress_callback=on_progress,
        use_oauth=False,
        allow_oauth_cache=True,
    )

    print(f"Downloading: {yt.title}")

    stream = (
        yt.streams
        .filter(progressive=True, file_extension="mp4")
        .order_by("resolution")
        .desc()
        .first()
    )

    stream.download(filename=VIDEO_FILENAME + VIDEO_EXTENSION)