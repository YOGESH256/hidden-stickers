"""Write a few words for a sticker and pick an emoji for it (step 4).

    python -m caption.write dog_cutout.png

Uses SmolVLM-256M, a ready-made small model that reads a picture and writes
text about it. We do not train it. It gets the cut-out on a white background
and is asked for a short caption.

The emoji comes from a plain lookup table: if the caption or the finder's
label names something in the table (cat, dog, man, cup ...) that emoji is
used. Only when nothing matches is the model asked for a mood word instead;
it is not good at moods and says "calm" for almost everything.
"""

import argparse
import re
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
MAX_WORDS = 5
CAPTION_ASK = "Write a very short caption for this picture, three to five words."
MOOD_ASK = "Which one word fits the mood of this picture best: {words}? Answer with one word."
EMOJI = {
    "happy": "😄",
    "funny": "😂",
    "cute": "🥰",
    "calm": "😌",
    "sleepy": "😴",
    "sad": "😢",
    "angry": "😠",
    "surprised": "😮",
    "serious": "😐",
    "cool": "😎",
}
NO_MOOD = "✨"  # used when the model's answer is not one of the words above
# Thing named in the caption or label -> emoji. Checked in this order.
THINGS = {
    "kitten": "🐱", "cat": "🐱", "puppy": "🐶", "dog": "🐶", "bird": "🐦", "horse": "🐴", "fish": "🐟",
    "rabbit": "🐰", "bear": "🐻", "snail": "🐌", "butterfly": "🦋", "flower": "🌸", "tree": "🌳",
    "baby": "👶", "girl": "👧", "boy": "👦", "woman": "👩", "man": "👨", "face": "🙂", "person": "🧑", "people": "👥",
    "pizza": "🍕", "cake": "🍰", "apple": "🍎", "pepper": "🫑", "fruit": "🍓", "food": "🍽️", "coffee": "☕", "cup": "☕",
    "bottle": "🍾", "car": "🚗", "bicycle": "🚲", "bike": "🚲", "boat": "⛵", "plane": "✈️", "ball": "⚽",
    "book": "📖", "phone": "📱", "laptop": "💻", "chair": "🪑", "bag": "🎒", "backpack": "🎒", "hat": "🎩",
    "shoe": "👟", "guitar": "🎸", "clock": "🕒", "house": "🏠", "building": "🏢", "toy": "🧸",
}
# The model likes to start with these; a sticker caption reads better without.
OPENERS = ("an artistic rendering of", "artistic rendering of", "a painting of", "painting of", "a drawing of", "a picture of", "an image of", "a photo of", "a close-up of", "a close up of", "this is", "the image shows", "there is")
# The model sometimes guesses a person's race or origin from their looks. Such
# a guess does not belong on a sticker of a friend, so these words are removed
# from captions about people ("a black cat" is left alone).
PEOPLE = {"man", "men", "woman", "women", "person", "people", "boy", "girl", "guy", "lady", "child", "kid", "baby", "face", "friend", "couple"}
LOOKS = {"black", "white", "brown", "asian", "indian", "african", "american", "european", "hispanic", "latino", "latina", "caucasian", "arab", "chinese", "japanese", "korean", "mexican", "ethnic", "dark-skinned", "light-skinned", "skinned"}
# Words a caption should not end on.
DANGLING = {"who", "that", "which", "and", "or", "with", "of", "a", "an", "the", "is", "are", "her", "his", "their", "its", "to", "in", "on", "at"}
# A caption is cut at the first of these: "a man with a hat on" -> "a man".
JOINERS = {"with", "on", "in", "at", "that", "which", "is", "are", "over", "against", "sitting", "standing", "wearing", "looking"}


def on_white(cut: Image.Image, longest: int = 512) -> Image.Image:
    """The cut-out trimmed to its subject, on white, at most `longest` pixels wide or tall."""
    cut = cut.convert("RGBA")
    box = cut.getchannel("A").point([255 if v > 31 else 0 for v in range(256)]).getbbox()
    cut = cut.crop(box) if box else cut
    back = Image.new("RGBA", cut.size, (255, 255, 255, 255))
    back.alpha_composite(cut)
    back.thumbnail((longest, longest), Image.Resampling.LANCZOS)
    return back.convert("RGB")


def tidy_caption(text: str) -> str:
    """Boil the model's sentence down to a short name for the thing.

    'A picture of a brown and black cat is on a white background.'
    -> 'A brown and black cat'
    """
    text = re.split(r"[.\n!?]", text.strip())[0].strip(" \"'`*:-")
    stripped = True
    while stripped:  # openers can be stacked: "A close-up of an image of a man"
        stripped = False
        for opener in OPENERS:
            if text.lower().startswith(opener + " "):
                text, stripped = text[len(opener) + 1 :], True
    words = text.split()
    for n, word in enumerate(words):
        if n >= 2 and word.lower() in JOINERS:
            words = words[:n]
            break
    # The thing itself is named last ("a big brown fluffy cat"), so when the
    # name is too long keep its end, not its start.
    if any(word.lower().strip(",") in PEOPLE for word in words):
        words = [word for word in words if word.lower().strip(",") not in LOOKS]
        # Removing a word can leave "an woman" or "a old man": fix the article.
        for n in range(len(words) - 1):
            if words[n].lower() in ("a", "an"):
                article = "an" if words[n + 1][:1].lower() in "aeiou" else "a"
                words[n] = article.capitalize() if words[n][0].isupper() else article
    words = words[-MAX_WORDS:]
    # A caption cut short reads badly ("Face of a man who"): drop dangling end words.
    while words and words[-1].lower() in DANGLING:
        words.pop()
    text = " ".join(words)
    if not any(letter.isalpha() for letter in text):
        return ""  # the model sometimes answers with just a number: no caption is better
    return text[:1].upper() + text[1:]


def thing_emoji(text: str) -> str:
    """The emoji for the first thing in THINGS that `text` names, or ''."""
    words = set(re.findall(r"[a-z]+", text.lower()))
    words |= {word[:-1] for word in words if word.endswith("s")}  # cats -> cat
    return next((sign for thing, sign in THINGS.items() if thing in words), "")


class Captioner:
    def __init__(self, dev: torch.device):
        self.dev = dev
        self.processor = AutoProcessor.from_pretrained(MODEL)
        # One 512-pixel view of the picture instead of many tiles: much faster,
        # and a sticker does not have small print that needs zooming in.
        self.processor.image_processor.size = {"longest_edge": 512}
        self.model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.float32).to(dev).eval()

    @torch.no_grad()
    def ask(self, picture: Image.Image, question: str, max_new_tokens: int = 24) -> str:
        """The model's answer to one question about one picture."""
        chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = self.processor.apply_chat_template(chat, add_generation_prompt=True)
        inputs = self.processor(text=prompt, images=[picture], return_tensors="pt").to(self.dev)
        ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = ids[0, inputs["input_ids"].shape[1] :]  # only what the model added
        return self.processor.decode(new, skip_special_tokens=True).strip()

    def write(self, cut: Image.Image, label: str = "") -> tuple[str, str]:
        """(caption, emoji) for one cut-out. `label` is the finder's name for it."""
        picture = on_white(cut)
        caption = tidy_caption(self.ask(picture, CAPTION_ASK))
        emoji = thing_emoji(caption) or thing_emoji(label)
        if not emoji:
            mood = self.ask(picture, MOOD_ASK.format(words=", ".join(EMOJI)), max_new_tokens=6).lower()
            emoji = next((sign for word, sign in EMOJI.items() if word in mood), NO_MOOD)
        return caption, emoji


def main() -> None:
    parser = argparse.ArgumentParser(description="Caption a cut-out picture")
    parser.add_argument("pictures", type=Path, nargs="+")
    args = parser.parse_args()

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    captioner = Captioner(dev)
    for path in args.pictures:
        with Image.open(path) as opened:
            caption, emoji = captioner.write(opened.convert("RGBA"))
        print(f"{path.name}: {emoji} {caption}")


if __name__ == "__main__":
    main()
