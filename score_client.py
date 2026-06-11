

import requests

def post_score(player_name: str, completion_time: float):
    """Send the winning score to the FastAPI leaderboard server."""
    try:
        requests.post(
            "http://localhost:8000/api/score",
            json={"name": player_name, "time_seconds": completion_time},
            timeout=2
        )
    except Exception as e:
        print(f"Could not post score: {e}")

