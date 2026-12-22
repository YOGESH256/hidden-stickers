# The explainer video

A 59 second square video (1080 x 1080) of what the app does, with the real app filmed at its real speed.
The video itself is `runs/video/hidden_stickers.mp4`. It is not in git: it is a large file that these scripts can make again.

| File | Job |
|---|---|
| `script.json` | The spoken words, the voice and its speed |
| `voice.py` | Speaks the script with Kokoro-82M and notes when each word is said |
| `try_photos.mjs` | Runs photos through the real app and saves the stickers it makes |
| `place.py` | Finds the spot in the photo each sticker came from |
| `film_app.mjs` | Drops a photo on the real app in headless Chrome and films it |
| `stage.html` | Draws the picture for any moment `t` of the video |
| `render.mjs` | Takes all 1,769 frames and joins them with the sound (about 45 seconds) |
| `chrome.mjs` | Drives Chrome. Used by the other three |

Needs Node 22 or newer, Chrome, ffmpeg and a Python that has `kokoro`. Photos go in `runs/video/photos/`.

```sh
.venv/bin/python scripts/serve_site.py --port 8010 --keep --test-dir runs/video   # leave running
node video/try_photos.mjs http://localhost:8010/ runs/video/found friends picnic cat moto couple husky
.venv/bin/python video/place.py runs/video picnic cat
HF_HUB_OFFLINE=1 <python with kokoro> video/voice.py runs/video/voice
node video/film_app.mjs http://localhost:8010/ runs/video/film friends.jpg
node video/render.mjs runs/video                  # or: --at 2,9.5,30  for single pictures
```

After changing only words, run `voice.py` and `render.mjs`: the pictures follow the voice by themselves.

## Photos

Only free photos from the web. None of the owner's own photos may be used here.

| Name | From | Licence |
|---|---|---|
| `friends` | https://stocksnap.io/photo/group-friends-M16QHPDGYJ (Helena Lopes) | CC0 |
| `picnic` | https://stocksnap.io/photo/friends-picnic-3IVBNKC2JH (Helena Lopes) | CC0 |
| `couple` | https://stocksnap.io/photo/senior-couple-CUVC2INVAV | CC0 |
| `husky` | https://stocksnap.io/photo/husky-animal-VS1UAW8WLU | CC0 |
| `cat` | https://www.rawpixel.com/image/3282380/free-photo-image-cat-animal-kitten | CC0 |
| `moto` | https://www.rawpixel.com/image/3307003/free-photo-image-motorcycle-cc0-creative-commons | CC0 |

## Where the numbers come from

52 and 74 in 100: things found with the 5 surest boxes, `docs/JOURNEY.md` section 6. About 1.5 in 100:
82.2% against 83.7%, `docs/TEACHING_FACES.md`. Cat 99 and bench 13: the judge's own scores on that photo.
