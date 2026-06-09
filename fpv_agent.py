import math
import json
import re
import cv2
import torch
import numpy as np
import pandas as pd
import google.generativeai as genai
from transformers import AutoImageProcessor, SwinModel
from google.ai.generativelanguage import Content
from torch.nn import CosineSimilarity
from PIL import Image

class Select2PlanFPVAgent:
    def __init__(self, gemini_api_key, model_name='models/gemini-2.0-flash', device="cuda"):
        """
        Initializes the Select2Plan framework (Training-Free ICL-Based Planning).
        """
        self.device = device
        
        # 1. Initialize Vision-Language Model (VLM)
        genai.configure(api_key=gemini_api_key)
        self.vlm = genai.GenerativeModel(model_name=model_name)
        
        # 2. Initialize Swin Transformer for Experiential Memory Retrieval
        model_id = "microsoft/swin-large-patch4-window7-224"
        self.processor = AutoImageProcessor.from_pretrained(model_id, use_fast=True)
        self.encoder = SwinModel.from_pretrained(model_id).to(self.device)
        self.cossim = CosineSimilarity(dim=1, eps=1e-6)

        # 3. Memory Banks
        self.memory_embeddings = None
        self.memory_dataframe = None
        
        # 4. Episodic Memory (Compass)
        self.compass = [[] for _ in range(24)] # 24 bins for 360° (15° each), index 6 is 'ahead'
        self.step_count = 0
        self.rotations = 0
        
        # Maps action ID to array shift (e.g., rotating left shifts objects to the right in relative view)
        self.rotation_map = {
            1: -3,  # Rotate 45° right
            2: -2,  # Rotate 30° right
            3: -1,  # Rotate 15° right
            4:  0,  # Move forward
            5:  1,  # Rotate 15° left
            6:  2,  # Rotate 30° left
            7:  3   # Rotate 45° left
        }

    def load_experiential_memory(self, embeddings_path, dataframe_path):
        """Loads the database of prior experiences for In-Context Learning."""
        self.memory_embeddings = torch.load(embeddings_path).to(self.device)
        self.memory_dataframe = pd.read_csv(dataframe_path, index_col=0)

    # ==========================================
    # VISUAL PROMPTING
    # ==========================================
    def _calculate_ellipse_points(self, center, axes, angle, num_points):
        """Calculates coordinates for the visual prompting overlay."""
        points = []
        angle_rad = np.deg2rad(angle)
        for t in np.linspace(0, -np.pi, num_points):
            x = center[0] + axes[0] * np.cos(t) * np.cos(angle_rad) - axes[1] * np.sin(t) * np.sin(angle_rad)
            y = center[1] + axes[0] * np.cos(t) * np.sin(angle_rad) + axes[1] * np.sin(t) * np.cos(angle_rad)
            points.append((int(x), int(y)))
        return points

    def annotate_frame(self, rgb_image, num_points=7):
        """Overlays numerical visual prompts onto the frame."""
        img = np.array(rgb_image)[:, :, ::-1].copy()
        height, width, _ = img.shape
        center = (width // 2, height)
        axes = (width // 2 - 30, int(height * 0.25))
        
        ellipse_points = self._calculate_ellipse_points(center, axes, 0, num_points)
        for label, point in zip(range(1, num_points + 1), ellipse_points):
            cv2.putText(img, str(label), (point[0]-7, point[1]-7), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    # ==========================================
    # EPISODIC MEMORY (COMPASS)
    # ==========================================
    def update_compass(self, detected_objects, chosen_command):
        """Updates the front view, then rotates the compass based on the action."""
        # 1. Update 'Ahead' (Index 6)
        for obj in detected_objects:
            if obj not in self.compass[6]:
                self.compass[6].append(obj)
                
        # 2. Shift based on rotation
        try:
            command_idx = int(chosen_command)
            shift = self.rotation_map.get(command_idx, 0)
            if shift != 0:
                self.compass = self.compass[-shift:] + self.compass[:-shift]
                
            # Track consecutive rotations to detect loops
            if command_idx in [1, 7]:
                self.rotations += 1
            else:
                self.rotations = 0
        except ValueError:
            pass

    def get_compass_context(self):
        """Translates the 24-bin compass array into a text prompt."""
        nav_string = ""
        
        left_objs = list(set([x for xs in self.compass[0:4] for x in xs]))
        nav_string += f"On your left: {left_objs}.\n" if left_objs else "On your left: not explored.\n"
        
        nav_string += f"Ahead of you: {self.compass[6]}.\n" if self.compass[6] else "Ahead of you: not explored.\n"
        
        right_objs = list(set([x for xs in self.compass[8:12] for x in xs]))
        nav_string += f"On your right: {right_objs}.\n" if right_objs else "On your right: not explored.\n"
        
        nav_string += f"Behind you: {self.compass[17]}.\n" if self.compass[17] else "Behind you: not explored.\n"
        
        return nav_string.strip()

    # ==========================================
    # EXPERIENTIAL MEMORY (MMR RETRIEVAL)
    # ==========================================
    def retrieve_mmr_context(self, current_image, target_obj, prompt_template, k=5, lambda_param=0.8):
        """
        Retrieves context using Maximal Marginal Relevance (MMR) to balance similarity to the current
        view and diversity among the retrieved examples.
        """
        if self.memory_embeddings is None: return []

        # Encode current observation
        inputs = self.processor(current_image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            inf_vect = self.encoder(**inputs).last_hidden_state.mean(dim=1)

        # 1. Calculate similarity of all memory items to the query
        query_sims = self.cossim(inf_vect, self.memory_embeddings).detach().cpu() # Shape (N,)
        
        # Optional: Filter dataframe by target_obj if you only want task-specific memories
        # d_df = self.memory_dataframe[self.memory_dataframe["goal"] == target_obj]
        # valid_indices = d_df.index.tolist()
        
        valid_indices = list(range(len(self.memory_dataframe)))
        selected_indices = []

        # 2. MMR Selection Loop
        for _ in range(min(k, len(valid_indices))):
            if not selected_indices:
                # First selection: simply the most similar
                best_idx = valid_indices[torch.argmax(query_sims[valid_indices]).item()]
            else:
                # Subsequent selections: balance relevance vs. novelty
                best_score = -float('inf')
                best_idx = -1
                
                selected_embeddings = self.memory_embeddings[selected_indices]
                
                for idx in valid_indices:
                    # Relevance to query
                    relevance = query_sims[idx].item()
                    
                    # Maximum similarity to already selected items (Redundancy)
                    candidate_emb = self.memory_embeddings[idx].unsqueeze(0)
                    sim_to_selected = self.cossim(candidate_emb, selected_embeddings)
                    redundancy = torch.max(sim_to_selected).item()
                    
                    # MMR Formula: Lambda * Relevance - (1 - Lambda) * Redundancy
                    mmr_score = lambda_param * relevance - (1 - lambda_param) * redundancy
                    
                    if mmr_score > best_score:
                        best_score = mmr_score
                        best_idx = idx
                        
            selected_indices.append(best_idx)
            valid_indices.remove(best_idx)

        # 3. Build Gemini Chat History
        history = []
        sel_df = self.memory_dataframe.iloc[selected_indices]
        
        for _, row in sel_df.iterrows():
            content_user = Content()
            # If your dataset saves the compass state, inject it:
            compass_state = row.get('compass', "not explored") 
            formatted_prompt = prompt_template.replace("TARGET_OBJ", row["goal"]).replace("still_empty", str(compass_state))
            
            # NOTE: Load the image file mapped in the dataframe here for the user prompt
            # image_data = pathlib.Path(f"dataset/{row['ts']}.png").read_bytes()
            content_user.parts = [
                # {'inline_data': {"mime_type": "image/jpeg", "data": image_data}},
                {'text': formatted_prompt}
            ]
            content_user.role = "user"
            history.append(content_user)

            content_model = Content()
            answer_json = {
                "objects": row.get("object", []),
                "explanation": row.get("expl", ""),
                "command": str(row.get("answer", 0)),
                "next_step_command": "0" 
            }
            content_model.parts = [{'text': json.dumps(answer_json)}]
            content_model.role = "model"
            history.append(content_model)

        return history

    # ==========================================
    # CORE EXECUTION
    # ==========================================
    def get_action(self, current_image, target_obj):
        """Main pipeline: Annotates, retrieves memory, prompts VLM, updates state."""
        self.step_count += 1
        
        # Clear compass periodically to avoid hallucination buildup
        if self.step_count % 15 == 0:
            self.compass = [[] for _ in range(24)]

        annotated_img = self.annotate_frame(current_image)
        compass_string = self.get_compass_context()
        
        # Loop warning logic
        loop_warning = f"WARNING: You rotated {self.rotations} times in a row. Head towards open space!" if self.rotations > 5 else "No recent loops."

        prompt_text = f"""
        NAVIGATION MEMORY: 
        {compass_string}
        
        {loop_warning}

        TASK: Navigate to a {target_obj}.
        You are given an annotated picture of what you can see from your camera.

        COMMAND SYSTEM GUIDE:
        - Commands 1, 2, 3: Rotate Right (45°, 30°, 15°)
        - Command 4: Move forward
        - Commands 5, 6, 7: Rotate Left (15°, 30°, 45°)
        - Command 8/9: Look up/down (Not displayed)
        - Command 0: Target Reached

        STEPS:
        a. Identify objects semantically related to the {target_obj}.
        b. If you don't see the target, explore by moving towards open space.
        c. Use the NAVIGATION MEMORY to remember objects outside your current view.
        
        Reply strictly in this JSON format:
        {{
            "objects": ["obj1", "obj2"],
            "explanation": "reasoning",
            "command": "number",
            "next_step_command": "number"
        }}
        """

        # Retrieve ICL History using MMR
        history = self.retrieve_mmr_context(current_image, target_obj, prompt_text, k=3, lambda_param=0.8)
        
        chat = self.vlm.start_chat(history=history)
        try:
            response = chat.send_message(
                [prompt_text, annotated_img],
                generation_config=genai.types.GenerationConfig(temperature=0.0)
            )
            answer_text = response.text
        except Exception as e:
            print(f"VLM API Error: {e}")
            return None

        # Parse JSON securely using regex to strip markdown blocks
        try:
            match = re.search(r'\{.*\}', answer_text, re.DOTALL)
            if match:
                parsed_response = json.loads(match.group(0))
            else:
                raise ValueError("No JSON found")
        except:
            parsed_response = {"objects": [], "command": "4", "explanation": "Fallback"}

        # Update Episodic Memory based on VLM's decision
        command = parsed_response.get("command", 4)
        detected_objects = parsed_response.get("objects", [])
        self.update_compass(detected_objects, command)
                
        return parsed_response