"""VLM による表情判定。順序の偏りで答えているだけの判定は採用しない。"""
from collections import Counter

NORMAL = "通常・その他"
LABELS = ["大爆笑", "絶叫", "驚愕", NORMAL]
MIN_VOTES = 3
MODEL_7B = "Qwen/Qwen2-VL-7B-Instruct"
MODEL_2B = "Qwen/Qwen2-VL-2B-Instruct"


def choose_model(vram_gb):
    if vram_gb >= 15:
        return MODEL_7B
    if vram_gb >= 5.5:
        return MODEL_2B
    return None


def parse_label(text):
    hits = [label for label in LABELS if label in text]
    if not hits and "通常" in text:
        return NORMAL
    return hits[0] if len(hits) == 1 else None


def vote(ask):
    """選択肢の順序を変えて4回尋ね、3回以上一致した答えだけを返す。"""
    answers = Counter()
    for i in range(len(LABELS)):
        label = parse_label(ask(LABELS[i:] + LABELS[:i]))
        if label:
            answers[label] += 1
    if answers:
        label, votes = answers.most_common(1)[0]
        if votes >= MIN_VOTES:
            return label
    return None


class ExpressionJudge:
    def __init__(self, model_id):
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        self.torch = torch
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto")
        self.processor = AutoProcessor.from_pretrained(model_id)

    def judge(self, images):
        """PIL 画像のリスト (時系列) から表情を返す。判定できなければ None。"""
        return vote(lambda options: self._ask(images, options))

    def is_reliable(self):
        """無地の画像に一貫した感情を答えるモデルは、画像を見ていない。"""
        from PIL import Image
        blank = Image.new("RGB", (462, 360), (128, 128, 128))
        return self.judge([blank] * 3) in (None, NORMAL)

    def _ask(self, images, options):
        from qwen_vl_utils import process_vision_info
        prompt = (f"これは同じVTuberのアバターを時系列に並べた画像です。目と口の開き方から表情を判断し、"
                  f"[{', '.join(options)}] の中から最も適切なものを1つだけ返してください。"
                  f"それ以外の文字は出力しないでください。")
        messages = [{"role": "user", "content":
                     [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs,
                                return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=15)
        return self.processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
