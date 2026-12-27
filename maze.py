import numpy as np
import random
import matplotlib.pyplot as plt
maze=np.array([
    [0,0,0,0,0],
    [0,1,1,0,0],
    [0,0,0,0,0],
    [0,1,0,1,0],
    [0,0,0,0,0]
])

start=(0,0)
target=(4,4)

actions={
    0:(0,1),#right
    1:(0,-1),#left
    2:(1,0),#down
    3:(-1,0)#up
}

def is_valid(position):
    row,col=position
    if row<0 or row>=5:
        return False
    if col<0 or col>=5:
        return False
    if maze[row][col]==1:
        return False
    return True


def get_reward(position):
    if position==target:
        return 100
    elif not is_valid(position):
        return -10
    return -5

q_table=np.zeros((5,5,4))

epsilon=1.0
alpha=0.1
gamma=0.9

def choose_action(position):
    if random.random()<epsilon:
        return random.randint(0,3)
    else:
        return np.argmax(q_table[position])

def update_q_table(position,action,reward,new_position):
    old_value=q_table[position][action]
    future_value=np.max(q_table[new_position])
    new_value=old_value+alpha*(reward+gamma*future_value-old_value)
    q_table[position][action]=new_value

def draw_maze():
    plt.imshow(maze,cmap="binary")
    plt.grid(True)
    plt.title("Maze Path")
    plt.xticks(range(5))
    plt.yticks(range(5))
    plt.plot(path_cols,path_rows,color="blue",marker='o',label="AI Path")
    plt.scatter(start[1],start[0],color="green",label="start",zorder=3)
    plt.scatter(target[1],target[0],color="red",label="target",zorder=3)
    plt.legend()
    plt.show()

def draw_learning_graph():
    plt.plot(range(100,episodes+1,100),average_steps_history,marker='o')
    plt.xlabel("Episodes")
    plt.ylabel("Average Steps")
    plt.title("Learning Progress")
    plt.grid(True)
    plt.show()

def draw_success_graph():
    plt.plot(range(100,episodes+1,100),success_rate_history,marker='o')
    plt.xlabel("Episodes")
    plt.ylabel("Success Rate (%)")
    plt.title("Success Rate during training")
    plt.ylim(0,100)
    plt.grid(True)
    plt.show()

episodes=1000
max_steps=100
success_count=0
total_success_steps=0
steps_history=[]
success_history=[]
for episode in range(episodes):
    position=start
    total_steps=0
    success=0
    for step in range(max_steps):
        total_steps+=1
        action=choose_action(position)
        move=actions[action]
        new_position=(position[0]+move[0],
              position[1]+move[1])
        reward=get_reward(new_position)
        if not is_valid(new_position):
            new_position=position
        update_q_table(position,action,reward,new_position)
        position=new_position
        if position==target:
            success=1
            success_count+=1
            total_success_steps+=total_steps
            break
    success_history.append(success)
    epsilon=max(0.05,epsilon*0.995)
    steps_history.append(total_steps)
print("sucessful episodes: ",success_count)
print("epsiodes: ",episode,"steps: ",total_steps)
if success_count>0:
    print("average successful steps: ",total_success_steps/success_count)
else:
    print("no successful episodes")
for i in range(0,episodes,100):
    average=sum(steps_history[i:i+100])/len(steps_history[i:i+100])
    print("Epsiodes: ",i+1,"to",i+100,"Average_steps: ",average)
    group=success_history[i:i+100]
    success_rate=sum(group)/len(group)*100
    print("Epsiodes: ",i+1,"to",i+100,"Success Rate: ",success_rate,"%")

average_steps_history=[]
for i in range(0,episodes,100):
    group=steps_history[i:i+100]
    average=sum(group)/len(group)
    average_steps_history.append(average)
success_rate_history=[]
for i in range(0,episodes,100):
    group=success_history[i:i+100]
    sucess_rate=sum(group)/len(group)*100
    success_rate_history.append(success_rate)

def get_learned_path():
    position=start
    path=[position]
    for step in range(25):
        action=np.argmax(q_table[position])
        move=actions[action]
        new_position=(
            move[0]+position[0],move[1]+position[1]
        )
        if not is_valid(new_position):
            break
        position=new_position
        path.append(position)
        if position==target:
            break
    return path
def get_random_path():
    position=start
    path=[position]
    for i in range(25):
        action=random.randint(0,3)
        move=actions[action]
        new_position=(position[0]+move[0],position[1]+move[1])
        if is_valid(new_position):
          position=new_position
          path.append(position)
        if position==target:
          break
    return path
    
path=get_learned_path()
random_path=get_random_path()
path_rows=[p[0] for p in path]
path_cols=[p[1]for p in path]

draw_maze()
draw_learning_graph()
draw_success_graph()

def compare_paths():
    plt.imshow(maze,cmap="binary")
    plt.grid(True)
    plt.xticks(range(5))
    plt.yticks(range(5))
    random_rows=[p[0]for p in random_path]
    random_cols=[p[1]for p in random_path]
    plt.plot(random_cols,random_rows,color="orange",marker="o",label="Before Training")
    plt.plot(path_cols,path_rows,color="blue",marker="o",label="After Training")
    plt.scatter(start[1],start[0],color="green",label="start",zorder=3)
    plt.scatter(target[1],target[0],color="red",label="target",zorder=3)
    plt.title("Before vs After learning")
    plt.legend()
    plt.show()
            
compare_paths()  

def run_experiment(test_alpha, test_gamma, test_epsilon, test_reward):
    test_q_table = np.zeros((5, 5, 4))
    current_epsilon = test_epsilon

    steps_history = []
    success_history = []

    for episode in range(1000):
        position = start
        total_steps = 0
        success = 0

        for step in range(100):
            total_steps += 1

            if random.random() < current_epsilon:
                action = random.randint(0, 3)
            else:
                action = np.argmax(test_q_table[position])

            move = actions[action]
            new_position = (
                position[0] + move[0],
                position[1] + move[1]
            )

            if new_position == target:
                reward = 100
            elif not is_valid(new_position):
                reward = -10
            else:
                reward = test_reward

            if not is_valid(new_position):
                new_position = position

            old_value = test_q_table[position][action]
            future_value = np.max(test_q_table[new_position])

            new_value = old_value + test_alpha * (
                reward + test_gamma * future_value - old_value
            )

            test_q_table[position][action] = new_value
            position = new_position

            if position == target:
                success = 1
                break

        steps_history.append(total_steps)
        success_history.append(success)

        current_epsilon = max(0.05, current_epsilon * 0.995)

    final_steps = steps_history[-100:]
    final_success = success_history[-100:]

    average_steps = sum(final_steps) / len(final_steps)
    success_rate = sum(final_success) / len(final_success) * 100

    return average_steps, success_rate


def compare_experiments():
    experiments = [
        ("Alpha 0.01", 0.01, 0.9, 1.0, -5),
        ("Alpha 0.1", 0.1, 0.9, 1.0, -5),
        ("Alpha 0.5", 0.5, 0.9, 1.0, -5),
        ("Gamma 0.5", 0.1, 0.5, 1.0, -5),
        ("Gamma 0.9", 0.1, 0.9, 1.0, -5),
        ("Epsilon 0.5", 0.1, 0.9, 0.5, -5),
        ("Reward -1", 0.1, 0.9, 1.0, -1),
        ("Baseline", 0.1, 0.9, 1.0, -5)
    ]

    names = []
    average_steps = []
    success_rates = []

    for name, a, g, e, r in experiments:
        avg, rate = run_experiment(a, g, e, r)

        names.append(name)
        average_steps.append(avg)
        success_rates.append(rate)

        print(name, "Average steps:", avg,
              "Success rate:", rate, "%")

    plt.figure(figsize=(10, 5))
    plt.bar(names, average_steps)
    plt.xlabel("Experiments")
    plt.ylabel("Average steps (final 100 episodes)")
    plt.title("Comparison of Q-Learning Experiments")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.bar(names, success_rates)
    plt.xlabel("Experiments")
    plt.ylabel("Success rate (%)")
    plt.title("Success Rate Comparison")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


compare_experiments()
