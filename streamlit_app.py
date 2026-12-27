import streamlit as st
import numpy as np
import random

st.set_page_config(page_title="Maze Runner AI", page_icon="🤖")

st.title("🤖 Maze Runner - Q-Learning AI")
st.write("Train an AI agent to find its way through a 5x5 maze!")

ROWS = 5
COLS = 5

START = (0, 0)
GOAL = (4, 4)

WALLS = {(1, 1), (1, 3), (2, 3), (3, 1)}

ACTIONS = [
    (-1, 0),  # Up
    (1, 0),   # Down
    (0, -1),  # Left
    (0, 1)    # Right
]


def valid_moves(state):
    moves = []

    for action in range(4):
        dr, dc = ACTIONS[action]
        nr = state[0] + dr
        nc = state[1] + dc

        if (0 <= nr < ROWS and 0 <= nc < COLS
                and (nr, nc) not in WALLS):
            moves.append(action)

    return moves


def train_agent():
    q_table = np.zeros((ROWS, COLS, 4))

    alpha = 0.1
    gamma = 0.9
    epsilon = 1.0

    successes = 0
    total_steps = 0

    for episode in range(1000):
        state = START

        for step in range(100):
            moves = valid_moves(state)

            if random.random() < epsilon:
                action = random.choice(moves)
            else:
                action = max(
                    moves,
                    key=lambda a: q_table[state[0], state[1], a]
                )

            dr, dc = ACTIONS[action]
            next_state = (state[0] + dr, state[1] + dc)

            if next_state == GOAL:
                reward = 100
                done = True
            else:
                reward = -1
                done = False

            next_moves = valid_moves(next_state)

            if done:
                future_reward = 0
            else:
                future_reward = max(
                    q_table[next_state[0], next_state[1], a]
                    for a in next_moves
                )

            old_value = q_table[state[0], state[1], action]

            q_table[state[0], state[1], action] = (
                old_value + alpha *
                (reward + gamma * future_reward - old_value)
            )

            state = next_state

            if done:
                successes += 1
                total_steps += step + 1
                break

        epsilon = max(0.05, epsilon * 0.995)

    return q_table, successes, total_steps


def find_path(q_table):
    state = START
    path = [START]
    visited = {START}

    for _ in range(25):
        if state == GOAL:
            return path

        moves = valid_moves(state)

        action = max(
            moves,
            key=lambda a: q_table[state[0], state[1], a]
        )

        dr, dc = ACTIONS[action]
        state = (state[0] + dr, state[1] + dc)

        if state in visited:
            break

        path.append(state)
        visited.add(state)

    return path


if "trained" not in st.session_state:
    st.session_state.trained = False


if st.button("🚀 Train AI Agent"):
    with st.spinner("Training the AI agent..."):
        q_table, successes, total_steps = train_agent()

        st.session_state.q_table = q_table
        st.session_state.successes = successes
        st.session_state.total_steps = total_steps
        st.session_state.trained = True


if st.session_state.trained:
    st.success("Training completed!")

    st.metric("Successful episodes", " / ".join(
        [str(st.session_state.successes), "1000"]
    ))

    if st.session_state.successes > 0:
        average = (
            st.session_state.total_steps /
            st.session_state.successes
        )
        st.metric("Average successful steps", f"{average:.2f}")

    path = find_path(st.session_state.q_table)

    if path[-1] == GOAL:
        st.subheader("🗺️ Learned Maze Path")

        for r in range(ROWS):
            cells = []

            for c in range(COLS):
                position = (r, c)

                if position == START:
                    symbol = "🟢"
                elif position == GOAL:
                    symbol = "🏁"
                elif position in WALLS:
                    symbol = "⬛"
                elif position in path:
                    symbol = "🟦"
                else:
                    symbol = "⬜"

                cells.append(symbol)

            st.markdown("　".join(cells))

        st.write("🟢 Start | 🏁 Goal | ⬛ Wall | 🟦 Learned path")

    else:
        st.warning("The agent has not found a complete path yet.")

else:
    st.info("Click 'Train AI Agent' to begin learning!")
