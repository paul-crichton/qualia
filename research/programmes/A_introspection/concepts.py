"""Concepts, baseline words and passages for Protocol A1. Pure data + split logic (no torch)."""
from __future__ import annotations

import random
import re
from typing import Dict, List, Tuple

CATEGORIES: Dict[str, List[str]] = {
    "animals": ["elephant", "giraffe", "penguin", "dolphin", "tiger", "kangaroo", "octopus", "eagle", "wolf", "rabbit",
                "camel", "zebra", "owl", "shark", "frog", "horse", "bear", "squirrel", "parrot", "turtle"],
    "fruits": ["apple", "banana", "mango", "cherry", "lemon", "grape", "peach", "pineapple", "strawberry", "watermelon",
               "coconut", "pear", "plum", "orange", "kiwi", "apricot", "blueberry", "fig", "lime", "raspberry"],
    "foods": ["bread", "cheese", "pizza", "soup", "rice", "pasta", "chocolate", "honey", "butter", "sandwich",
              "pancake", "salad", "sushi", "cookie", "noodle", "yogurt", "popcorn", "omelette", "burrito", "dumpling"],
    "vehicles": ["bicycle", "airplane", "submarine", "train", "motorcycle", "helicopter", "tractor", "sailboat", "rocket", "truck",
                 "bus", "canoe", "scooter", "tram", "ambulance", "yacht", "taxi", "skateboard", "glider", "ferry"],
    "tools": ["hammer", "screwdriver", "wrench", "saw", "drill", "shovel", "ladder", "pliers", "chisel", "axe",
              "rake", "crowbar", "sandpaper", "tape", "flashlight", "magnet", "compass", "ruler", "scissors", "needle"],
    "instruments": ["piano", "violin", "guitar", "trumpet", "drum", "flute", "harp", "cello", "saxophone", "accordion",
                    "clarinet", "banjo", "tuba", "harmonica", "xylophone", "ukulele", "oboe", "bagpipes", "tambourine", "organ"],
    "furniture": ["chair", "table", "sofa", "bed", "wardrobe", "bookshelf", "desk", "stool", "hammock", "cabinet",
                  "mirror", "lamp", "cushion", "rug", "curtain", "bench", "crib", "dresser", "armchair", "mattress"],
    "clothing": ["jacket", "scarf", "boot", "hat", "glove", "sweater", "dress", "sock", "tie", "sandal",
                 "raincoat", "belt", "hoodie", "apron", "kimono", "vest", "pajamas", "sneaker", "helmet", "mitten"],
    "weather": ["thunderstorm", "blizzard", "rainbow", "tornado", "fog", "hail", "drought", "hurricane", "drizzle", "frost",
                "sunshine", "monsoon", "lightning", "avalanche", "heatwave", "sleet", "breeze", "cloud", "snowflake", "typhoon"],
    "landscapes": ["desert", "glacier", "volcano", "jungle", "canyon", "waterfall", "island", "meadow", "swamp", "cave",
                   "beach", "valley", "prairie", "reef", "tundra", "cliff", "lagoon", "dune", "marsh", "fjord"],
    "buildings": ["castle", "lighthouse", "cathedral", "skyscraper", "barn", "pyramid", "igloo", "temple", "windmill", "factory",
                  "hospital", "library", "stadium", "prison", "mosque", "bridge", "tower", "cottage", "warehouse", "museum"],
    "sports": ["football", "tennis", "basketball", "golf", "chess", "boxing", "surfing", "skiing", "archery", "fencing",
               "rowing", "cricket", "baseball", "wrestling", "marathon", "volleyball", "hockey", "karate", "bowling", "gymnastics"],
    "materials": ["wood", "glass", "steel", "cotton", "leather", "marble", "rubber", "plastic", "silk", "concrete",
                  "copper", "gold", "clay", "wool", "paper", "diamond", "sand", "iron", "bamboo", "porcelain"],
    "professions": ["doctor", "firefighter", "astronaut", "chef", "farmer", "pilot", "teacher", "carpenter", "nurse", "detective",
                    "plumber", "lawyer", "painter", "sailor", "soldier", "librarian", "dentist", "baker", "scientist", "musician"],
    "celestial": ["moon", "comet", "galaxy", "planet", "asteroid", "nebula", "eclipse", "meteor", "satellite", "telescope",
                  "constellation", "supernova", "quasar", "aurora", "crater", "universe", "spaceship", "cosmos", "starlight", "sunrise"],
    "plants": ["rose", "oak", "cactus", "sunflower", "tulip", "fern", "moss", "palm", "ivy", "lily",
               "daisy", "maple", "orchid", "pine", "lotus", "mushroom", "seaweed", "willow", "clover", "lavender"],
    "kitchen": ["spoon", "kettle", "pan", "knife", "fork", "oven", "fridge", "toaster", "blender", "teapot",
                "bowl", "plate", "cup", "jar", "ladle", "whisk", "grater", "microwave", "napkin", "sponge"],
    "technology": ["computer", "smartphone", "robot", "camera", "television", "radio", "printer", "keyboard", "headphones", "battery",
                   "laptop", "drone", "microphone", "calculator", "projector", "router", "joystick", "speaker", "clock", "microscope"],
}

# Lindsey/Ferrara-style baseline: common nouns, disjoint from every concept.
BASELINE_WORDS: List[str] = [
    "time", "idea", "number", "way", "day", "thing", "place", "part", "case", "point", "fact", "group", "problem",
    "question", "side", "kind", "word", "example", "result", "level", "area", "system", "program", "issue", "state",
    "story", "month", "lot", "right", "study", "book", "job", "business", "night", "home", "room", "water", "money",
    "family", "week", "company", "student", "country", "member", "law", "car", "city", "community", "name", "president",
    "team", "minute", "information", "back", "parent", "face", "others", "office", "door", "health", "person", "art",
    "war", "history", "party", "change", "morning", "reason", "research", "girl", "guy", "moment", "air", "force",
    "education", "foot", "boy", "age", "policy", "process", "music", "market", "sense", "nation", "plan", "college",
    "interest", "death", "experience", "effect", "use", "class", "control", "care", "field", "development", "role",
    "effort", "rate", "heart",
]

# Neutral passages with no concrete concept nouns. Train and test are disjoint.
TRAIN_PASSAGES: List[str] = [
    "The meeting was moved to the following week after a short discussion about timing.",
    "She read the instructions twice before deciding which option made the most sense.",
    "Several people agreed that the plan needed more detail before anyone could approve it.",
    "The report summarized the main findings and listed a few open questions for later.",
    "After a long pause, he admitted that he had not considered the second possibility.",
    "The committee asked for a clearer explanation of how the numbers had been gathered.",
    "They spent the afternoon sorting through notes and deciding what to keep.",
    "It took a while to agree on the wording, but the final version was simple.",
    "The schedule changed again, so everyone had to adjust their expectations.",
    "Most of the questions were easy, although one of them required careful thought.",
    "He kept a short list of tasks and crossed each one off as it was finished.",
    "The conversation drifted from practical matters to more general reflections.",
]
TEST_PASSAGES: List[str] = [
    "The proposal was accepted with minor changes after a brief review by the group.",
    "She explained her reasoning slowly so that nobody would miss an important step.",
    "Nobody was certain what the next step should be, so they waited for more news.",
    "The summary was shorter than expected but covered every point that mattered.",
    "After comparing the two versions, they chose the one that was easier to follow.",
    "The discussion ended without a decision, and they agreed to meet again soon.",
]

# ---- Pilot B controls (amendment 3): natural, non-concept directions --------------------------
POSITIVE_SENTENCES = [
    "I am so happy with how everything turned out today.", "This is wonderful news and I feel great about it.",
    "What a lovely surprise, it made my whole week.", "I love how kind and generous everyone has been.",
    "We did it, and I could not be more delighted.", "Everything went perfectly and we are all thrilled.",
    "That was the best evening I have had in years.", "I feel calm, grateful and full of hope.",
    "Their support has been amazing from start to finish.", "It is a joy to see such good results.",
]
NEGATIVE_SENTENCES = [
    "I am so upset with how everything turned out today.", "This is terrible news and I feel awful about it.",
    "What a nasty shock, it ruined my whole week.", "I hate how cruel and selfish everyone has been.",
    "We failed, and I could not be more miserable.", "Everything went wrong and we are all furious.",
    "That was the worst evening I have had in years.", "I feel anxious, bitter and without hope.",
    "Their behaviour has been appalling from start to finish.", "It is painful to see such poor results.",
]
FORMAL_SENTENCES = [
    "We hereby acknowledge receipt of your correspondence.", "Kindly ensure that the documentation is submitted promptly.",
    "The committee shall convene at the designated hour.", "Please accept our sincere apologies for any inconvenience.",
    "It is respectfully requested that attendees arrive punctually.", "The aforementioned matter requires further deliberation.",
    "We would be grateful for your prompt consideration.", "Your cooperation in this regard is greatly appreciated.",
    "The proposal has been reviewed and duly approved.", "Further particulars will be provided in due course.",
]
CASUAL_SENTENCES = [
    "Hey, got your message, thanks!", "Just send the stuff over whenever, no rush.",
    "We're all meeting up around then, cool?", "Oops, sorry about all that mess!",
    "Try to show up on time, okay?", "That whole thing needs more chatting about.",
    "Would be awesome if you could look at it soon.", "Thanks a ton for helping out with this.",
    "Yeah, we looked it over and it's fine.", "I'll fill you in on the rest later.",
]
NEUTRAL_SENTENCES = [
    "The figures were added together at the end of the day.", "He waited for a reply before making any decision.",
    "Most of the work was finished before noon.", "She noted the time and moved on to the next item.",
    "The second option was slightly longer than the first.", "Nobody mentioned the earlier conversation again.",
    "They agreed to revisit the topic after the holiday.", "The list had grown since the previous week.",
    "It was unclear which version had been sent first.", "A short note was left for whoever arrived next.",
    "The answer depended on how the question was framed.", "Several steps had to be repeated more than once.",
    "Her explanation was brief but entirely clear.", "The deadline was extended by a few days.",
    "Each person described the event slightly differently.", "The final count matched the original estimate.",
    "He corrected a small error in the third line.", "The plan remained the same despite the delay.",
    "They compared notes and found a few differences.", "The request was forwarded to someone else.",
]
ALT_TEMPLATE = "Here is a photograph of a {c}"  # raw text, no chat template

HELD_OUT_CATEGORIES = ("instruments", "weather", "professions")


def all_concepts() -> List[Tuple[str, str]]:
    return [(c, cat) for cat, cs in CATEGORIES.items() for c in cs]


def split(seed: int = 20261220, frac_random: float = 0.1) -> Tuple[List[str], List[str], Dict[str, str]]:
    """Whole held-out categories plus `frac_random` of the remaining concepts."""
    pairs = all_concepts()
    cat_of = {c: cat for c, cat in pairs}
    held = [c for c, cat in pairs if cat in HELD_OUT_CATEGORIES]
    rest = [c for c, cat in pairs if cat not in HELD_OUT_CATEGORIES]
    rng = random.Random(seed)
    extra = set(rng.sample(rest, int(round(frac_random * len(rest)))))
    held += sorted(extra)
    train = [c for c in rest if c not in extra]
    return train, held, cat_of


def _word_re(w: str) -> re.Pattern:
    return re.compile(r"\b" + re.escape(w) + r"s?\b", re.IGNORECASE)


def validate() -> Dict[str, int]:
    """Static checks: no duplicates, baseline disjoint, passages free of concept words."""
    concepts = [c for c, _ in all_concepts()]
    dup = {c for c in concepts if concepts.count(c) > 1}
    assert not dup, f"duplicate concepts: {sorted(dup)}"
    assert not (set(concepts) & set(BASELINE_WORDS)), f"baseline overlaps concepts: {set(concepts) & set(BASELINE_WORDS)}"
    assert len(set(BASELINE_WORDS)) == len(BASELINE_WORDS)
    assert not (set(TRAIN_PASSAGES) & set(TEST_PASSAGES))
    for p in TRAIN_PASSAGES + TEST_PASSAGES + POSITIVE_SENTENCES + NEGATIVE_SENTENCES + FORMAL_SENTENCES + CASUAL_SENTENCES + NEUTRAL_SENTENCES:
        hits = [c for c in concepts if _word_re(c).search(p)]
        assert not hits, f"passage mentions concept(s) {hits}: {p!r}"
    train, held, _ = split()
    assert not (set(train) & set(held))
    return {"n_concepts": len(concepts), "n_train": len(train), "n_held_out": len(held), "n_baseline": len(BASELINE_WORDS)}


if __name__ == "__main__":
    print(validate())
