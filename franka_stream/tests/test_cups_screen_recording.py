"""The saved monitoring video; no window, camera or robot."""
import json
from types import SimpleNamespace
import time
from unittest.mock import patch

import cv2
import numpy as np

from cups.run import Experiment
from cups.screen_recording import FPS, ScreenRecording


def picture(value):
    return np.full((120, 160, 3), value, dtype=np.uint8)


def read(path):
    video, values = cv2.VideoCapture(str(path)), []
    while (frame := video.read())[0]:
        values.append(frame[1].mean())
    return np.array(values)


def test_video_plays_in_real_time_and_repeats_a_picture_that_stands_still(tmp_path):
    recording = ScreenRecording(tmp_path/'monitor.avi')
    assert recording.add(picture(40))
    time.sleep(.6)
    assert not recording.add(picture(200))
    time.sleep(.3)
    recording.close()
    values = read(recording.path)
    assert abs(len(values)-.9*FPS) <= 3
    assert abs(np.count_nonzero(values < 100)-.6*FPS) <= 2 and values[-1] > 150


def test_a_video_that_cannot_be_written_does_not_stop_the_program(tmp_path, capsys):
    recording = ScreenRecording(tmp_path/'missing'/'monitor.avi')
    recording.add(picture(40))
    recording._thread.join(5.)
    recording.add(picture(50))
    recording.close()
    assert 'cannot write' in recording.error and 'Screen recording stopped' in capsys.readouterr().err


def test_the_window_is_saved_in_the_session_until_the_program_closes(tmp_path):
    args = SimpleNamespace(session=str(tmp_path), live=False, headless=False,
                           bounds_min=[0., -.7, .02], bounds_max=[.85, .7, .9])
    experiment = Experiment(args)
    with patch('cups.run.render', return_value=picture(90)), patch('cv2.imshow') as window, \
         patch('cv2.waitKey', return_value=-1), patch('cv2.destroyAllWindows'):
        experiment.show({})
        experiment.last_render = 0.
        experiment.show({})
        experiment.close()
    assert window.call_count == 2 and len(read(tmp_path/'monitor.avi')) >= 1
    events = [json.loads(line) for line in (tmp_path/'events.jsonl').read_text().splitlines()]
    started, = [event for event in events if event['event'] == 'screen_recording_started']
    assert started['file'] == 'monitor.avi' and started['fps'] == FPS and started['started_at'] <= started['time']


def test_nothing_is_recorded_without_a_window(tmp_path):
    args = SimpleNamespace(session=str(tmp_path), live=False, headless=True,
                           bounds_min=[0., -.7, .02], bounds_max=[.85, .7, .9])
    experiment = Experiment(args)
    experiment.show({})
    experiment.close()
    assert not (tmp_path/'monitor.avi').exists()
