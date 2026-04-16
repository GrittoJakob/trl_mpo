import torch
import numpy as np
from writer.logging import logging

def evaluate(args, actor, eval_env, writer, device, grad_updates):
    """
    Run evaluation episodes using the current policy (self.actor)
    and return the average total reward per episode.
    """

    
    with torch.no_grad():
        total_rewards = []
        episode_len = []
        action_list = []

        # Iterate over defined number of eval episodes
        for ep_idx in range(args.evaluate_episode_num):
                
                # Set running variables to zero
                total_reward = 0.0
                ep_steps= 0.0

                # Reset environment at the beginning of each episode
                state, _ = eval_env.reset()

                # Loop over one episode
                while True:

                    # Convert state to tensor on the correct device
                    state_tensor = torch.as_tensor(
                        state, dtype=torch.float32, device=device
                        )

                    # Get action from actor
                    action = actor.action(state_tensor, deterministic = True)   # Already numpy 
                    action_list.append(action)

                    # Environment step
                    next_state, reward, terminated, truncated, info = eval_env.step(action)
    
                    done = terminated or truncated
                    ep_steps +=1

                    # Accumulate reward
                    total_reward += reward
                    if done:
                        break
                    state =  next_state
                total_rewards.append(total_reward)
                episode_len.append(ep_steps)
      

    mean_return = float(np.mean(total_rewards))
    mean_episode_len = float(np.mean(episode_len))
    
    print(f"Eval Return: {mean_return:.2f}")
    metrics = {
        "eval/episodic_return": mean_return,
        "eval/episodic_length": mean_episode_len,
    }

    logging(metrics, grad_updates, writer)
    
