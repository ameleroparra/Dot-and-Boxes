import json
import os

from transformers import AutoModelForImageTextToText, AutoProcessor

from prompts import build_prompt, parse_move


class VLM:
    def __init__(self):
        print("Loading Qwen3-VL-4B...")
        self.model = AutoModelForImageTextToText.from_pretrained(
            "Qwen/Qwen3-VL-4B-Instruct", dtype="auto", device_map="auto"
        )
        self.processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-4B-Instruct")
        print("VLM ready!")

    def get_move(self, screenshot_path, json_path=None):
        available_moves = []
        if json_path and os.path.exists(json_path):
            with open(json_path, encoding="utf-8") as f:
                state = json.load(f)
            available_moves = state.get("move_info", {}).get("available_moves", [])

        player = "Blue"
        if available_moves and state.get("current_player") is not None:
            player = "Red" if state["current_player"] == 0 else "Blue"

        prompt_text = build_prompt(player, available_moves)

        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": screenshot_path},
                {"type": "text", "text": prompt_text},
            ],
        }]

        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt"
        )
        inputs = inputs.to(self.model.device)

        generated_ids = self.model.generate(**inputs, max_new_tokens=128)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        response = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        move = parse_move(response)
        if move is None:
            print(f"Failed to parse VLM response: {response!r}")
        return move
