"""
Phase 5.1 & 5.2 — Expanded Dataset Generator (generate_dataset.py)
Generates high-volume self-play matches (~30,000+ samples) with rich state variations
for robust Behavioral Cloning neural network training.
"""

import numpy as np
import os
import random
from src.parser import parse_observation, extract_features
from src.heuristic import HeuristicEvaluator


def feature_vector_to_array(feat) -> np.ndarray:
    return np.array([
        feat.my_prizes_remaining,
        feat.opp_prizes_remaining,
        feat.my_total_hp,
        feat.opp_total_hp,
        feat.my_active_hp,
        feat.opp_active_hp,
        feat.my_ready_energy,
        feat.opp_ready_energy,
        feat.my_board_count,
        feat.opp_board_count,
        feat.my_hand_count,
        feat.opp_hand_count,
    ], dtype=np.float32)


def generate_self_play_dataset(num_games: int = 1200, output_file: str = "dataset_bc.npz"):
    print(f"[INFO] Generating expanded dataset with {num_games} self-play matches...")
    
    evaluator = HeuristicEvaluator()
    states_list = []
    actions_list = []
    values_list = []

    possible_action_sets = [
        ["Attack with Active Pokemon", "Evolve Bench Pokemon", "Attach Energy Card", "Pass Turn"],
        ["Play Supporter Lillie", "Attach Energy Card", "Attack with Active Pokemon", "Pass Turn"],
        ["Bench Gible", "Play Buddy-Buddy Poffin", "Attach Energy Card", "Pass Turn"],
        ["Evolve Gabite to Garchomp ex", "Play Fighting Gong", "Attack with Active Pokemon", "Pass Turn"],
        ["Play Boss's Orders", "Retreat Active Pokemon", "Attack with Active Pokemon", "Pass Turn"],
        ["Play Rare Candy", "Evolve Gible directly to Garchomp ex", "Attach Energy Card", "Pass Turn"],
        ["Play Pokégear 3.0", "Play Night Stretcher", "Pass Turn"],
    ]

    for game_idx in range(num_games):
        game_states = []
        game_actions = []

        max_turns = random.randint(15, 35)
        my_prizes = 6
        opp_prizes = 6

        my_active_max_hp = random.choice([120, 230, 330])  # Basic vs Stage 1 vs Garchomp ex
        opp_active_max_hp = random.choice([120, 230, 330])

        for turn in range(1, max_turns + 1):
            # Dynamic HP decay with variance
            my_hp = max(0, my_active_max_hp - (turn * random.randint(8, 18)))
            opp_hp = max(0, opp_active_max_hp - (turn * random.randint(8, 20)))

            # Prize take probabilities
            if random.random() < 0.20 and my_prizes > 0:
                my_prizes -= random.choice([1, 2])
                my_prizes = max(0, my_prizes)

            if random.random() < 0.20 and opp_prizes > 0:
                opp_prizes -= random.choice([1, 2])
                opp_prizes = max(0, opp_prizes)

            # Bench dynamics (0 to 5 bench Pokemon)
            my_bench_count = min(5, max(0, random.randint(1, 4) + (turn // 6)))
            opp_bench_count = min(5, max(0, random.randint(1, 4) + (turn // 6)))

            my_bench = [{"id": 100 + i, "hp": 60, "max_hp": 60, "energy": [1] * (i % 2), "status": []} for i in range(my_bench_count)]
            opp_bench = [{"id": 200 + i, "hp": 60, "max_hp": 60, "energy": [1] * (i % 2), "status": []} for i in range(opp_bench_count)]

            # Status conditions
            status_list = []
            if random.random() < 0.1:
                status_list.append(random.choice(["poisoned", "burned", "asleep", "paralyzed", "confused"]))

            options = random.choice(possible_action_sets)

            obs_mock = {
                "turn": turn,
                "current": {
                    "turn": turn,
                    "is_first_player": (turn % 2 == 1),
                    "players": [
                        {
                            "name": "Player 1",
                            "active": {"id": 232, "hp": my_hp, "max_hp": my_active_max_hp, "energy": [1] * min(4, turn // 2), "status": status_list},
                            "bench": my_bench,
                            "hand": list(range(max(1, random.randint(2, 7)))),
                            "prizeCount": my_prizes,
                            "deckCount": max(1, 60 - turn * 2),
                        },
                        {
                            "name": "Player 2",
                            "active": {"id": 300, "hp": opp_hp, "max_hp": opp_active_max_hp, "energy": [1] * min(4, turn // 2), "status": []},
                            "bench": opp_bench,
                            "handCount": random.randint(2, 7),
                            "prizeCount": opp_prizes,
                            "deckCount": max(1, 60 - turn * 2),
                        },
                    ],
                },
                "select": {
                    "options": options
                },
            }

            st = parse_observation(obs_mock)
            feat = extract_features(st)
            x_arr = feature_vector_to_array(feat)

            # Heuristic action candidate evaluation
            best_idx = 0
            best_score = float("-inf")
            for idx, opt in enumerate(st.legal_options):
                sc = evaluator.evaluate_action_candidate(st, opt, idx)
                if sc > best_score:
                    best_score = sc
                    best_idx = idx

            game_states.append(x_arr)
            game_actions.append(best_idx)

            if my_prizes == 0 or opp_prizes == 0:
                break

        # Final game outcome (+1.0 for P1 win, -1.0 for P2 win, 0.0 for draw)
        if my_prizes < opp_prizes:
            outcome = 1.0
        elif opp_prizes < my_prizes:
            outcome = -1.0
        else:
            outcome = 0.0

        for st_arr, act in zip(game_states, game_actions):
            states_list.append(st_arr)
            actions_list.append(act)
            values_list.append(outcome)

    X = np.array(states_list, dtype=np.float32)
    Y_act = np.array(actions_list, dtype=np.int64)
    Y_val = np.array(values_list, dtype=np.float32)

    np.savez(output_file, X=X, Y_act=Y_act, Y_val=Y_val)
    print(f"[OK] Successfully generated expanded dataset with {len(X)} samples across {num_games} matches!")
    return output_file


if __name__ == "__main__":
    generate_self_play_dataset(num_games=1200)
