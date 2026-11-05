import os

from nanovllm import LLM, SamplingParams


def main():
    path = "/media/leixian/Seagate_Expansion/Models/Qwen3-VL-2B-Instruct"
    image_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resource/images/cat.jpg")

    llm = LLM(path)
    sampling_params = SamplingParams(temperature=0.7, max_tokens=256)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": "请描述这张图片。"},
            ],
        }
    ]
    outputs = llm.generate_vl(messages, sampling_params)
    print()
    print(f"Completion: {outputs[0]['text']!r}")


if __name__ == "__main__":
    main()
