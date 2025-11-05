"""
Tic-Tac-Toe using Q-learning (Reinforcement Learning)
Agent learns to play Tic-Tac-Toe by training against a random opponent.
Save as: tic_tac_toe_q.py
"""
import numpy as np
import random
import pickle

# -------------------------------
# a. Environment
# -------------------------------
class TicTacToe:
    def __init__(self):
        self.reset()

    def reset(self):
        """Reset the board and game status"""
        self.board = [' '] * 9  # 3x3 board as list
        self.done = False
        self.winner = None
        return self.get_state()

    def get_state(self):
        """Return current board as a string (for Q-table key)"""
        return ''.join(self.board)

    def available_actions(self):
        """Return list of available positions (0-8)"""
        return [i for i, x in enumerate(self.board) if x == ' ']

    def step(self, action, player):
        """
        Make a move on the board.
        Returns: next_state, reward, done
        """
        if self.board[action] != ' ':
            raise ValueError("Invalid Action")
        self.board[action] = player
        self.done, self.winner = self.check_game_status()

        # reward is decided by caller (because reward depends on who just moved)
        # but we'll provide a simple default mapping here:
        if self.done:
            if self.winner == 'X':   # 'X' is RL agent in this script
                reward = 1.0
            elif self.winner == 'O': # opponent
                reward = -1.0
            else:
                reward = 0.5  # draw
        else:
            reward = 0.0
        return self.get_state(), reward, self.done

    def check_game_status(self):
        """Check if the game is finished"""
        b = self.board
        wins = [
            (0,1,2), (3,4,5), (6,7,8),  # rows
            (0,3,6), (1,4,7), (2,5,8),  # cols
            (0,4,8), (2,4,6)            # diagonals
        ]
        for (i,j,k) in wins:
            if b[i] == b[j] == b[k] != ' ':
                return True, b[i]
        if ' ' not in b:
            return True, None  # draw
        return False, None

# -------------------------------
# c. Q-learning agent
# -------------------------------
class QLearningAgent:
    def __init__(self, alpha=0.5, gamma=0.9,
                 epsilon=1.0, epsilon_decay=0.9995, min_epsilon=0.01):
        self.q_table = {}  # state -> np.array(9)
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

    def get_q_values(self, state):
        """Return Q-values for a state, initialize if not present"""
        if state not in self.q_table:
            self.q_table[state] = np.zeros(9, dtype=np.float32)
        return self.q_table[state]

    def choose_action(self, state, available_actions):
        """Epsilon-greedy action selection (returns action index)"""
        if random.random() < self.epsilon:
            return random.choice(available_actions)
        q_values = self.get_q_values(state)
        # mask unavailable actions
        masked_q = np.full(9, -np.inf)
        masked_q[available_actions] = q_values[available_actions]
        return int(np.argmax(masked_q))

    def update_q(self, state, action, reward, next_state, done, next_available):
        """
        Q-learning update:
        Q(s,a) <- Q(s,a) + alpha * (reward + gamma * max_a' Q(s',a') - Q(s,a))
        """
        old_value = self.get_q_values(state)[action]
        if done:
            next_max = 0.0
        else:
            next_q = self.get_q_values(next_state)
            # only consider available actions in next state
            next_max = np.max(next_q[next_available]) if len(next_available) > 0 else 0.0
        self.q_table[state][action] = old_value + self.alpha * (reward + self.gamma * next_max - old_value)

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

# -------------------------------
# d. Training routine
# -------------------------------
def train_agent(episodes=30000, verbose=True):
    env = TicTacToe()
    agent = QLearningAgent()
    for ep in range(episodes):
        state = env.reset()
        done = False

        while not done:
            # Agent ('X') plays
            avail = env.available_actions()
            action = agent.choose_action(state, avail)
            next_state, reward, done = env.step(action, 'X')

            # If game ended after the agent move, update and break
            if done:
                agent.update_q(state, action, reward, next_state, done, [])
                state = next_state
                break

            # Opponent ('O') plays randomly
            opp_action = random.choice(env.available_actions())
            next_state_opp, reward_opp, done = env.step(opp_action, 'O')

            # Determine reward for agent after opponent move
            # reward_opp is reward after opponent move (1 if O wins => agent -1)
            if done:
                # If opponent won -> agent loses
                if env.winner == 'O':
                    agent_reward = -1.0
                elif env.winner == 'X':
                    agent_reward = 1.0
                else:
                    agent_reward = 0.5
            else:
                agent_reward = 0.0

            # Update Q using transition (state, action) -> next_state_opp (state after opponent move)
            next_avail = env.available_actions()
            agent.update_q(state, action, agent_reward, next_state_opp, done, next_avail)

            # move to next state
            state = next_state_opp

        # decay exploration
        agent.decay_epsilon()

        if verbose and ((ep+1) % (episodes//6) == 0 or ep == 0):
            print(f"Episode {ep+1}/{episodes}  Epsilon: {agent.epsilon:.4f}")

    print("Training completed!")
    return agent

# -------------------------------
# e. Testing / playing with trained agent
# -------------------------------
def print_board(board):
    """Pretty print the Tic-Tac-Toe board"""
    b = board
    print(f"{b[0]}|{b[1]}|{b[2]}")
    print("-+-+-")
    print(f"{b[3]}|{b[4]}|{b[5]}")
    print("-+-+-")
    print(f"{b[6]}|{b[7]}|{b[8]}")
    print()

def test_agent(agent, games=5, verbose=True):
    env = TicTacToe()
    wins = 0
    for g in range(games):
        state = env.reset()
        done = False
        if verbose:
            print(f"\nGame {g+1}")
        while not done:
            # Agent move
            action = agent.choose_action(state, env.available_actions())
            state, reward, done = env.step(action, 'X')
            if verbose:
                print_board(env.board)
            if done:
                if reward == 1.0:
                    if verbose: print("Agent wins!")
                    wins += 1
                elif reward == -1.0:
                    if verbose: print("Agent loses!")
                else:
                    if verbose: print("Draw!")
                break

            # Opponent random move
            opp_action = random.choice(env.available_actions())
            state, reward, done = env.step(opp_action, 'O')
            if verbose:
                print_board(env.board)
            if done:
                # reward here is for opponent move (if O won reward == -1 for agent)
                if reward == 1.0:
                    if verbose: print("Agent wins!")
                    wins += 1
                elif reward == -1.0:
                    if verbose: print("Agent loses!")
                else:
                    if verbose: print("Draw!")
                break
    print(f"\nOut of {games} games, agent won {wins} times.")

# -------------------------------
# Save / Load helpers
# -------------------------------
def save_agent(agent, path="q_agent.pkl"):
    with open(path, "wb") as f:
        pickle.dump(agent.q_table, f)
    print("Saved Q-table to", path)

def load_agent(path="q_agent.pkl"):
    agent = QLearningAgent()
    with open(path, "rb") as f:
        agent.q_table = pickle.load(f)
    print("Loaded Q-table from", path)
    return agent

# -------------------------------
# Run training and testing if executed directly
# -------------------------------
if __name__ == "__main__":
    trained_agent = train_agent(episodes=20000, verbose=True)
    save_agent(trained_agent, "q_agent.pkl")
    # Test / play 5 games
    test_agent(trained_agent, games=5, verbose=True)
