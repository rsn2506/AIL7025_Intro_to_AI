import time as tm

class Agent:
    def __init__(self, layout_file, prob_file):
        self._parse_prob_file(prob_file)
        self._parse_layout_file(layout_file)
        self._build_exact_1d_maps()
        
    def _parse_prob_file(self, prob_file):
        with open(prob_file, "r") as f:
            probs = f.readlines()
            self.ship_prob = float(probs[0].strip())
            self.p1_prob = [float(i) for i in probs[1].strip().split()]
            self.p2_prob = [float(i) for i in probs[2].strip().split()]
            rewards = [float(i) for i in probs[3].strip().split()]
            self.r_step, self.r_treasure, self.r_fort, self.r_pirate = rewards
            self.df = float(probs[4].strip())

    def _move(self, loc, action):
        delta = [[1, 0], [-1, 0], [0, -1], [0, 1]][action]
        return (loc[0] + delta[0], loc[1] + delta[1])

    def _split_pirate_areas(self, cells, p1_loc):
        visited = set()
        def dfs(start):
            comp = set()
            stack = [start]
            visited.add(start)
            while stack:
                curr = stack.pop()
                comp.add(curr)
                for a in range(4):
                    nloc = self._move(curr, a)
                    if nloc in cells and nloc not in visited:
                        visited.add(nloc)
                        stack.append(nloc)
            return comp
            
        c1 = dfs(p1_loc) if p1_loc else set()
        start2 = None
        for c in cells:
            if c not in visited:
                start2 = c
                break
        c2 = dfs(start2) if start2 else set()
        return c1, c2

    def _parse_layout_file(self, layout_file):
        with open(layout_file, "r") as f:
            rows = f.readlines()
            self.N = len(rows)
            self.land = set()
            self.treasures = []
            p_area_cells = set()
            p1_loc = None
            p2_loc = None
            
            for i, row in enumerate(rows):
                row = row.strip()
                for j, c in enumerate(row):
                    if c == "L": self.land.add((i, j))
                    elif c == "S": self.start_ship = (i, j)
                    elif c == "1":
                        p1_loc = (i, j)
                        p_area_cells.add((i, j))
                    elif c == "2":
                        p2_loc = (i, j)
                        p_area_cells.add((i, j))
                    elif c == "!": p_area_cells.add((i, j))
                    elif c == "T": self.treasures.append((i, j))
                    elif c == "F": self.fort = (i, j)
                    
            self.p1_area, self.p2_area = self._split_pirate_areas(p_area_cells, p1_loc)
            self.start_p1 = p1_loc
            self.start_p2 = p2_loc
            self.start_treasures = tuple(sorted(self.treasures))

    def _valid_ship(self, loc):
        return 0 <= loc[0] < self.N and 0 <= loc[1] < self.N and loc not in self.land

    def _build_exact_1d_maps(self):
        """Unrolls the factored MDP into pure 1D integer arrays for maximum Python speed."""
        all_locs = [(i, j) for i in range(self.N) for j in range(self.N)]
        
        self.s_states = [loc for loc in all_locs if self._valid_ship(loc)]
        self.s_map = {loc: i for i, loc in enumerate(self.s_states)}
        
        self.p1_states = list(self.p1_area) if self.p1_area else [None]
        self.p1_map = {loc: i for i, loc in enumerate(self.p1_states)}
        
        self.p2_states = list(self.p2_area) if self.p2_area else [None]
        self.p2_map = {loc: i for i, loc in enumerate(self.p2_states)}
        
        powerset = [()]
        for treasure in self.start_treasures:
            powerset.extend([subset + (treasure,) for subset in powerset])
            
        self.t_states = [tuple(sorted(combo)) for combo in powerset]
        self.t_map = {loc: i for i, loc in enumerate(self.t_states)}

        self.S_len = len(self.s_states)
        self.P1_len = len(self.p1_states)
        self.P2_len = len(self.p2_states)
        self.T_len = len(self.t_states)
        
        # Strides for 1D Array access
        self.p2_stride = self.S_len
        self.p1_stride = self.S_len * self.P2_len
        self.t_stride = self.S_len * self.P2_len * self.P1_len
        self.TOTAL_STATES = self.T_len * self.t_stride

        # Ship Transitions - Strictly packed as (prob, n_id)
        self.s_trans = []
        for s_loc in self.s_states:
            action_list = []
            for a in range(4):
                res = {}
                for move_a in range(4):
                    prob = self.ship_prob if move_a == a else (1.0 - self.ship_prob) / 3.0
                    if prob > 0:
                        nloc = self._move(s_loc, move_a)
                        if not self._valid_ship(nloc): nloc = s_loc
                        n_id = self.s_map[nloc]
                        res[n_id] = res.get(n_id, 0.0) + prob
                action_list.append([(prob, n_id) for n_id, prob in res.items()])
            self.s_trans.append(action_list)
            
        # Pirate Transitions - Strictly packed as (prob, n_id)
        def _build_p_trans(p_states, p_area, p_prob, p_map):
            trans = []
            for loc in p_states:
                if loc is None:
                    trans.append([(1.0, 0)])
                else:
                    res = {}
                    for a in range(4):
                        if p_prob[a] > 0:
                            nloc = self._move(loc, a)
                            if nloc not in p_area: nloc = loc
                            n_id = p_map[nloc]
                            res[n_id] = res.get(n_id, 0.0) + p_prob[a]
                    trans.append([(prob, n_id) for n_id, prob in res.items()])
            return trans
            
        p1_trans = _build_p_trans(self.p1_states, self.p1_area, self.p1_prob, self.p1_map)
        p2_trans = _build_p_trans(self.p2_states, self.p2_area, self.p2_prob, self.p2_map)
        
        # Precompute Joint Pirate Moves (Step 1 Factorization)
        self.joint_p = [[[] for _ in range(self.P2_len)] for _ in range(self.P1_len)]
        for p1_id in range(self.P1_len):
            for p2_id in range(self.P2_len):
                for prob1, np1_id in p1_trans[p1_id]:
                    for prob2, np2_id in p2_trans[p2_id]:
                        self.joint_p[p1_id][p2_id].append((prob1 * prob2, np1_id, np2_id))

        # Lookups for collisions and rewards
        self.p1_to_s = [self.s_map.get(loc, -1) for loc in self.p1_states]
        self.p2_to_s = [self.s_map.get(loc, -1) for loc in self.p2_states]
        self.fort_id = self.s_map.get(self.fort, -1)
        
        self.next_t_map = [[t_id for _ in range(self.S_len)] for t_id in range(self.T_len)]
        for t_id, t_tuple in enumerate(self.t_states):
            for s_id, s_loc in enumerate(self.s_states):
                if s_loc in t_tuple:
                    new_t = tuple(t for t in t_tuple if t != s_loc)
                    self.next_t_map[t_id][s_id] = self.t_map[new_t]

    def learn_policy(self, time_limit):
        """
        Executes Factored Value Iteration: calculating Expected Post-Pirate Values (E_V)
        before calculating Ship Action Values (V).
        """
        start_time = tm.time()
        safe_exit = time_limit - 1.5 
        
        # Zero initialization guarantees mathematically sound convergence curves
        self.V = [0.0] * self.TOTAL_STATES
        self.E_V = [0.0] * self.TOTAL_STATES
        
        while tm.time() - start_time < safe_exit:
            max_delta = 0.0
            
            # 1. FACTOR STEP A: Precalculate Expected Post-Pirate Values (E_V)
            for t in range(self.T_len):
                t_offset = t * self.t_stride
                for s in range(self.S_len):
                    is_fort = (s == self.fort_id)
                    nt = self.next_t_map[t][s]
                    base_reward = self.r_step + (self.r_treasure if nt != t else 0.0)
                    nt_offset = nt * self.t_stride
                    
                    for p1 in range(self.P1_len):
                        p1_offset = p1 * self.p1_stride
                        for p2 in range(self.P2_len):
                            ev = 0.0
                            for prob, np1, np2 in self.joint_p[p1][p2]:
                                # Priority: Pirates over Fort over Treasure
                                if s == self.p1_to_s[np1] or s == self.p2_to_s[np2]:
                                    ev += prob * (self.r_step + self.r_pirate)
                                elif is_fort:
                                    ev += prob * (self.r_step + self.r_fort)
                                else:
                                    n_idx = nt_offset + np1 * self.p1_stride + np2 * self.p2_stride + s
                                    ev += prob * (base_reward + self.df * self.V[n_idx])
                            
                            idx = t_offset + p1_offset + p2 * self.p2_stride + s
                            self.E_V[idx] = ev

            # 2. FACTOR STEP B: Bellman Max Update over Ship Actions (V)
            for t in range(self.T_len):
                t_offset = t * self.t_stride
                for p1 in range(self.P1_len):
                    p1_offset = p1 * self.p1_stride
                    for p2 in range(self.P2_len):
                        base_idx = t_offset + p1_offset + p2 * self.p2_stride
                        
                        for s in range(self.S_len):
                            # Skip updating strictly terminal constraints (rewards trigger upon landing on them)
                            if s == self.fort_id or s == self.p1_to_s[p1] or s == self.p2_to_s[p2]:
                                self.V[base_idx + s] = 0.0
                                continue
                                
                            best_q = -float('inf')
                            for a in range(4):
                                q = 0.0
                                for prob_s, ns in self.s_trans[s][a]:
                                    q += prob_s * self.E_V[base_idx + ns]
                                if q > best_q:
                                    best_q = q
                                    
                            idx = base_idx + s
                            delta = abs(self.V[idx] - best_q)
                            if delta > max_delta:
                                max_delta = delta
                            self.V[idx] = best_q
                            
            # Break immediately when perfectly converged
            if max_delta < 1e-4:
                break

    def get_action(self, ship_location, pirate_locations, treasure_locations) -> int:
        """
        Retrieves the exact optimal action using the natively updated Expected Values (E_V).
        """
        s_id = self.s_map.get(ship_location, -1)
        p1_id = self.p1_map.get(pirate_locations[0], 0) if self.p1_states[0] else 0
        p2_id = self.p2_map.get(pirate_locations[1], 0) if self.p2_states[0] else 0
        t_id = self.t_map.get(tuple(sorted(treasure_locations)), -1)
        
        if s_id == -1 or t_id == -1: 
            return 0
            
        base_idx = t_id * self.t_stride + p1_id * self.p1_stride + p2_id * self.p2_stride
        best_a = 0
        best_q = -float('inf')
        
        for a in range(4):
            q = 0.0
            for prob_s, ns in self.s_trans[s_id][a]:
                q += prob_s * self.E_V[base_idx + ns]
            if q > best_q:
                best_q = q
                best_a = a
                
        return best_a