from .checkers_mdp_adapter import CheckersMDPAdapter

def policy_eval_in_place(mdp: CheckersMDPAdapter, policy: dict, gamma: float, theta: float) -> dict:
    V = {s: 0.0 for s in mdp.get_all_states()}
    while True:
        delta = 0
        for s in mdp.get_all_states():
            v_old = V[s]
            v_new = 0
            
            if s not in policy or not policy[s]:
                V[s] = 0.0
                continue

            for action, action_prob in policy[s].items():
                q_s_a = 0
                for s_next, prob_s_next in mdp.get_next_states(s, action).items():
                    reward = mdp.get_reward(s, action, s_next)
                    q_s_a += prob_s_next * (reward - gamma * V.get(s_next, 0.0))
                
                v_new += action_prob * q_s_a
            
            V[s] = v_new
            delta = max(delta, abs(v_old - v_new))
        
        if delta < theta:
            break
    return V
