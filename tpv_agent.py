import cv2
import re
import json
import torch
import numpy as np
import pandas as pd
import google.generativeai as genai
from transformers import AutoImageProcessor, SwinModel
from torch.nn import CosineSimilarity
from google.ai.generativelanguage import Content
from PIL import Image

class Select2PlanTPVAgent:
    def __init__(self, gemini_api_key, model_name='models/gemini-2.0-flash', device="cuda"):
        """
        Initializes the Select2Plan framework for Third-Person View (TPV) infrastructure-driven planning,
        using Swin Transformer + MMR for memory retrieval as described in the paper.
        """
        self.device = device
        genai.configure(api_key=gemini_api_key)
        self.vlm = genai.GenerativeModel(model_name=model_name)
        
        # Swin Transformer for Experiential Memory Retrieval
        model_id = "microsoft/swin-large-patch4-window7-224"
        self.processor = AutoImageProcessor.from_pretrained(model_id, use_fast=True)
        self.encoder = SwinModel.from_pretrained(model_id).to(self.device)
        self.cossim = CosineSimilarity(dim=1, eps=1e-6)
        
        # Memory Banks
        self.memory_embeddings = None
        self.memory_dataframe = None

    def load_experiential_memory(self, embeddings_path, dataframe_path):
        """Loads the visual embeddings and the dataframe of prior TPV experiences."""
        self.memory_embeddings = torch.load(embeddings_path).to(self.device)
        self.memory_dataframe = pd.read_csv(dataframe_path, index_col=0)

    # ==========================================
    # VISUAL PROMPTING (CONCENTRIC RINGS)
    # ==========================================
    def _generate_points(self, center, radius, num_points):
        """Generates equidistant points around a circumference."""
        points = []
        angle_step = 2 * np.pi / num_points 
        for i in range(num_points):
            x = center[0] + radius * np.cos(i * angle_step)
            y = center[1] + radius * np.sin(i * angle_step)
            points.append((int(x), int(y)))
        return points

    def _is_traversable(self, point, mask, radius=16):
        """Checks if a generated point overlaps with an obstacle in the binary mask."""
        if mask is None:
            return True
            
        point_mask = np.zeros_like(mask)
        cv2.circle(point_mask, point, radius, 255, -1)
        overlap = np.bitwise_and(point_mask, mask)
        
        overlap_pixels = np.sum(overlap > 0)
        threshold = ((radius - 0.1) ** 2) * np.pi
        return overlap_pixels > threshold

    def annotate_frame(self, rgb_image, start_coord, target_coord, traversable_mask=None, radius_step=60):
        """
        Draws concentric rings of valid candidate points from the robot to the target.
        """
        img = np.array(rgb_image)[:, :, ::-1].copy() 
        points_dict = {}
        
        # Draw Start and Target
        cv2.circle(img, start_coord, 16, (0, 0, 0), -1)
        cv2.circle(img, start_coord, 13, (255, 255, 255), -1)
        cv2.putText(img, "0", (start_coord[0]-8, start_coord[1]+8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

        cv2.circle(img, target_coord, 16, (0, 0, 0), -1)
        cv2.circle(img, target_coord, 13, (0, 0, 255), -1)

        # Generate Concentric Rings
        dist_start_end = np.linalg.norm(np.array(start_coord) - np.array(target_coord))
        n_circles = int(np.round(dist_start_end / radius_step))
        
        point_id = 1
        points_prev = []
        
        for r in range(n_circles):
            current_radius = radius_step * (1 + 0.8 * r)
            if current_radius < dist_start_end - 20:
                num_points = int(10 * (r + 1))
                ring_points = self._generate_points(start_coord, current_radius, num_points)
                
                for p in ring_points:
                    if p not in points_prev and self._is_traversable(p, traversable_mask):
                        cv2.circle(img, p, 16, (0, 0, 0), -1)
                        cv2.circle(img, p, 13, (255, 255, 255), -1)
                        
                        offset_x = 13 if point_id > 9 else 8
                        cv2.putText(img, str(point_id), (p[0]-offset_x, p[1]+7), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 if point_id > 9 else 0.8, (0, 0, 255), 2)
                        
                        points_dict[str(point_id)] = p
                        point_id += 1
                points_prev = ring_points

        annotated_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        return annotated_img, points_dict

    # ==========================================
    # EXPERIENTIAL MEMORY (MMR RETRIEVAL)
    # ==========================================
    def retrieve_mmr_context(self, current_image, prompt_template, k=2, lambda_param=0.8):
        """
        Retrieves context using Swin Transformer embeddings and Maximal Marginal Relevance (MMR).
        """
        if self.memory_embeddings is None: return []

        # Encode current TPV observation
        inputs = self.processor(current_image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            inf_vect = self.encoder(**inputs).last_hidden_state.mean(dim=1)

        # Calculate similarity of all memory items to the query
        query_sims = self.cossim(inf_vect, self.memory_embeddings).detach().cpu()
        
        valid_indices = list(range(len(self.memory_dataframe)))
        selected_indices = []

        # MMR Selection Loop
        for _ in range(min(k, len(valid_indices))):
            if not selected_indices:
                best_idx = valid_indices[torch.argmax(query_sims[valid_indices]).item()]
            else:
                best_score = -float('inf')
                best_idx = -1
                selected_embeddings = self.memory_embeddings[selected_indices]
                
                for idx in valid_indices:
                    relevance = query_sims[idx].item()
                    candidate_emb = self.memory_embeddings[idx].unsqueeze(0)
                    sim_to_selected = self.cossim(candidate_emb, selected_embeddings)
                    redundancy = torch.max(sim_to_selected).item()
                    
                    mmr_score = lambda_param * relevance - (1 - lambda_param) * redundancy
                    
                    if mmr_score > best_score:
                        best_score = mmr_score
                        best_idx = idx
                        
            selected_indices.append(best_idx)
            valid_indices.remove(best_idx)

        # Build Gemini Chat History
        history = []
        sel_df = self.memory_dataframe.iloc[selected_indices]
        
        for _, row in sel_df.iterrows():
            content_user = Content()
            
            # NOTE: User needs to implement loading the image file mapped in the dataframe here
            # image_data = pathlib.Path(f"dataset/{row['timestamp']}_t.png").read_bytes()
            content_user.parts = [
                # {'inline_data': {"mime_type": "image/png", "data": image_data}},
                {'text': prompt_template}
            ]
            content_user.role = "user"
            history.append(content_user)

            content_model = Content()
            # In TPV, 'luke_t' usually holds the list of selected numerical points
            content_model.parts = [{'text': f"FINAL: {str(row.get('luke_t', []))}"}]
            content_model.role = "model"
            history.append(content_model)

        return history

    # ==========================================
    # CORE EXECUTION
    # ==========================================
    def get_path(self, current_image, start_coord, target_coord, traversable_mask=None, horizon=3):
        """
        Main pipeline: Annotates the TPV image, queries the VLM, and returns physical waypoints.
        """
        annotated_img, points_dict = self.annotate_frame(
            current_image, start_coord, target_coord, traversable_mask
        )
        
        prompt_text = """
        You are presented an image of a robot at position 0. Its goal is to reach the red circle. 
        The rover can only move to labeled points. Your main objective is to avoid moving it to obstacles. 
        Choose the best trajectory directed towards the red circle. Try to choose points less direct in case there are obstacles in the way. 
        Note that if a point is overlapping with the red circle, it should be included in the trajectory. 
        
        Reply strictly with this format: FINAL: [<number>, <number>, ...].
        """

        # Retrieve ICL History using Swin + MMR
        history = self.retrieve_mmr_context(current_image, prompt_text, k=2, lambda_param=0.8)
        
        chat = self.vlm.start_chat(history=history)
        try:
            response = chat.send_message(
                [prompt_text, annotated_img],
                generation_config=genai.types.GenerationConfig(temperature=0.1)
            )
            answer_text = response.text
        except Exception as e:
            print(f"VLM API Error: {e}")
            return [start_coord]

        # Parse Output (e.g., "FINAL: [1, 5, 8]")
        chosen_points = []
        try:
            match = re.search(r'FINAL:\s*\[(.*?)\]', answer_text, re.IGNORECASE)
            if match:
                point_strings = match.group(1).split(',')
                chosen_points = [p.strip() for p in point_strings if p.strip()]
        except Exception as e:
            print(f"Parsing Error: {e}")

        # Enforce horizon limit
        if len(chosen_points) > horizon:
            chosen_points = chosen_points[:horizon]

        # Map numerical IDs back to (x, y) coordinates
        trajectory = []
        for p_id in chosen_points:
            clean_id = re.search(r'\d+', p_id)
            if not clean_id: continue
            
            val = points_dict.get(clean_id.group())
            if val:
                trajectory.append(val)
                # If the point is extremely close to the target, append target and end
                if np.linalg.norm(np.array(val) - np.array(target_coord)) < 70:
                    trajectory.append(target_coord)
                    break
                    
        return trajectory