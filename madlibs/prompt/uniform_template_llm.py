import random
import dataclasses

import litellm
from pydantic import BaseModel
from madlibs.prompt.base import PromptStrategy

DEBUG = False

class PromptOutput(BaseModel):
    prompt: str

@dataclasses.dataclass
class UniformTemplateLLM(PromptStrategy):
    """
    For each measured MIR attribute, sample that value uniformly at random and synthesize into a prompt with an LLM
    """
    model_id = "gemini/gemini-4-hydrogen"
    max_new_tokens = 512
    temperature = 1.0
    system_instruction = "Generate one prompt for a music generation model. The musical characteristics will be listed. Only return the propmt text itself."
    attributes = [
        {
            "attribute": "tempo",
            "description": "The tempo (in bpm) of the song",
            "minimum": 1,
            "maximum": 300
        },
        {
            "attribute": "rms_std",
            "description": "The standard deviation of the root mean squared (power) measure of the resulting audio. Convert to the actual rms std by dividing by 10 i.e. if the value passed in is 1, the rms_std should be 0.1. If the rms std is larger, the resulting song should have more loudness variation over time",
            "minimum": 0,
            "maximum": 2
        },
        {
            "attribute": "key",
            "description": "The musical key for the resulting audio. Convert the value for this attribute to a key with the following strategy: if the value is >= 0 and <= 11, the key will be major. If the value is >= 12 and <= 23, the key will be minor. The note name of the key is the value mod 12 with 0=C and 11=B. Use flat notes (no sharp notes) for accidentals. The final key will be something like A major or B minor",
            "minimum": 0,
            "maximum": 23
        },
        {
            "attribute": "piano",
            "description": "If this value is 1, include the instrument: piano in the resulting audio",
            "minimum": 0,
            "maximum": 1
        },
        {
            "attribute": "drums",
            "description": "If this value is 1, include the instrument: drums in the resulting audio",
            "minimum": 0,
            "maximum": 1
        },
        {
            "attribute": "bass_guitar",
            "description": "If this value is 1, include the instrument: bass guitar in the resulting audio",
            "minimum": 0,
            "maximum": 1
        },
        {
            "attribute": "synthesizer",
            "description": "If this value is 1, include the instrument: synthesizer in the resulting audio",
            "minimum": 0,
            "maximum": 1
        },
        {
            "attribute": "electric_guitar",
            "description": "If this value is 1, include the instrument: electric guitar in the resulting audio",
            "minimum": 0,
            "maximum": 1
        },
        {
            "attribute": "acoustic_guitar",
            "description": "If this value is 1, include the instrument: acoustic guitar in the resulting audio",
            "minimum": 0,
            "maximum": 1
        },
        {
            "attribute": "strings",
            "description": "If this value is 1, include the instrument: strings in the resulting audio",
            "minimum": 0,
            "maximum": 1
        },
        {
            "attribute": "drum_machine",
            "description": "If this value is 1, include the instrument: drum machine in the resulting audio",
            "minimum": 0,
            "maximum": 1
        },
        {
            "attribute": "synth_bass",
            "description": "If this value is 1, include the instrument: synth bass in the resulting audio",
            "minimum": 0,
            "maximum": 1
        },
        {
            "attribute": "synth_pad",
            "description": "If this value is 1, include the instrument: synth pad in the resulting audio",
            "minimum": 0,
            "maximum": 1
        }
    ]

    def get_prompts(self, n_prompts: int, seed: int | None = None) -> list[str]:
        random.seed(seed)
        
        prompts = []
        for _ in range(n_prompts):
            llm_message = ""
            for attribute in self.attributes:
                rand_value = random.randint(attribute["minimum"], attribute["maximum"])
                llm_message += ("The value of " + attribute["attribute"] + " is " + str(rand_value) + " (" + attribute["description"] + "). ")

            if DEBUG:
                print(self.system_instruction)
                print(llm_message)

            messages = [
                {"content": self.system_instruction, "role": "system"},
                {"content": llm_message, "role": "user"},
            ]
    
            response = litellm.completion(
                model= self.model_id,
                messages=messages,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                response_format=PromptOutput,
            )
    
            response_text = response["choices"][0]["message"]["content"].strip()
            output_obj = PromptOutput.model_validate_json(response_text)
    
            res = output_obj.prompt.strip()
            if DEBUG:
                print()
                print('result: ')
                print(res)

            prompts.append(res)

        return prompts