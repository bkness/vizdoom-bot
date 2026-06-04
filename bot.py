import vizdoom as vzd
import numpy as np
import cv2

# ── SETUP ───────────────────────────────────────────────
# A "game" object is your handle to the Doom engine.
game = vzd.DoomGame()

# Load a prebuilt scenario. "basic.cfg" spawns one enemy
# in a room — the simplest possible "see and shoot" task.
game.load_config(vzd.scenarios_path + "/basic.cfg")

# Bots retina is 60x45 pixels, and it sees in grayscale.
game.set_screen_format(vzd.ScreenFormat.RGB24)
game.set_window_visible(True)
game.init()

## Define movements as combinations of the 3 available buttons:
# 0: move left, 1: move right, 2: shoot.
MOVE_LEFT   = [1, 0, 0]
MOVE_RIGHT  = [0, 1, 0]
SHOOT       = [0, 0, 1]

# ── PERCEIVE ────────────────────────────────────────────
def find_target(frame):
    """Return the x-pixel of the enemy, or None if not seen.
    
    The enemy in basic.cfg is a brownish monster against grey
    walls. we isolate it by color - the simplist possible CV.
    """
     # frame arrives as (Height, Width, 3) in RGB.
    # OpenCV thinks in BGR and likes HSV for color filtering,
    # so we convert. (This conversion-juggling is normal CV life.)
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)

    # A mask: white pixels where color is "enemy-ish", black elsewhere.
    # These bounds are hand-tuned for the monster's brown.
    lower = np.array([0,  50,  50])
    upper = np.array([30, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)

    # Find clusters of white (the enemy blob).
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None  # saw nothing

    # Biggest blob = our target. Get its center x.
    biggest = max(contours, key=cv2.contourArea)
    x, _, w, _ = cv2.boundingRect(biggest)
    return x + w // 2   # center column of the enemy


# ── DECIDE ──────────────────────────────────────────────
def decide(target_x, frame_width):
    """Hand-written brain (Phase 1). Phase 3 replaces THIS
    function with a trained policy — everything else stays."""
    if target_x is None:
        return MOVE_RIGHT          # no enemy: sweep to search
    center = frame_width // 2
    if   target_x < center - 20: return MOVE_LEFT   # enemy left
    elif target_x > center + 20: return MOVE_RIGHT  # enemy right
    else:                        return SHOOT       # lined up — fire


# ── THE LOOP ────────────────────────────────────────────
for episode in range(10):
    game.new_episode()
    while not game.is_episode_finished():
        state = game.get_state()              # PERCEIVE (engine side)
        frame = state.screen_buffer           # the raw pixels
        target_x = find_target(frame)         # PERCEIVE (our CV)
        action = decide(target_x, frame.shape[1])  # DECIDE
        game.make_action(action)              # ACT

    print(f"Episode {episode} reward: {game.get_total_reward()}")

game.close()