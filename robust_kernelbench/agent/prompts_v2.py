import sys

from robust_kernelbench.agent.prompts_kb import (
    get_prompt_for_backend,
    get_prompt_kb_tts,
    get_prompt_kb_tts_multi_stage,
)

# Failure classification / error extraction / prompt selection now live in
# `prompt_common` so that they are testable without rendering prompts, and so that
# prompts_kb and this module stay focused on templates.  Re-exported for compatibility.
# (`choose_prompt` is defined at the bottom of this module as a facade.)
from robust_kernelbench.agent.prompt_common import (  # noqa: F401
    get_compile_error_info,
    get_correctness_error_info,
    get_generated_code,
    get_runtime_error_info,
    select_prompt_spec,
    PromptSpec,
)

EXAMPLE_IMPLEMENTATION='''import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


# The actual CUDA KERNEL Inline source code.
cuda_src = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>

__global__ void custom_kernel(// this will include the relevant function signature
) {
//The required more efficient CUDA KERNEL.
}

torch::Tensor custom_cuda_forward(// this will include the relevant `torch::Tensor`
) {
//The required torch CUDA function. That will call `custom_kernel`
}
"""


# The CPP Source that declares the CUDA KERNEL.
cpp_src="""
torch::Tensor custom_cuda_forward(//with the same function signature as the CUDA code.
 );
"""


# JIT compile the CUDA kernel
custom_kernel = load_inline(
    name="custom_cuda",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["custom_cuda_forward"],
    verbose=True, 
    extra_cuda_cflags=[], #additional flags
)


class ModelNew(nn.Module):
    """
    The required class ModelNew.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(# The required function signature.
    ) -> torch.Tensor:
        """
        The required forward function.
        """
        # this function should call the CUDA Kernel. 
        #e.g. custom_kernel.custom_cuda_forward( #with correct inputs )  
'''
INSTRUCTION = "You are an amazing CUDA Kernel Engineer. You will see a target pytorch implementation of a Model(), your job will be to rewrite it using efficient CUDA Kernels in the exact format as the 'example output' provided below."

REF_CODE_TORCH = "\n\nHere is the target pytorch implementation:\n```python\n{reference_code}\n```"
CODE_TORCH = "\n\nHere is the target pytorch implementation:\n```python\n{reference_code}\n```"
CODE_TORCH_CUDA = "\n\nHere is the target pytorch + cuda implementation:\n```python\n{reference_code}\n```"
BUG_CODE_TORCH_CUDA = "\n\nHere is the buggy pytorch + cuda implementation:\n```python\n{reference_code}\n```"

OUTPUT_FORMAT_CUDA = "\n\nYou need to output an inline CUDA kernel that can be compiled with pytorch and a pytorch nn.Module that you must call `ModelNew`. "
OUTPUT_FORMAT_CUDA += f"Here is an 'example output' with comments:\n```python\n{EXAMPLE_IMPLEMENTATION}\n```"
FINAL_INSTRUCTION = "\n\nNow implement a more efficient solution."

def generate_prompt(sample, **kwargs):
    """Generates a prompt from the reference code..."""
    reference_code = sample["code"]
    output_prompt = ""
    output_prompt += INSTRUCTION
    output_prompt += REF_CODE_TORCH.format(reference_code=reference_code)
    output_prompt += OUTPUT_FORMAT_CUDA
    output_prompt += FINAL_INSTRUCTION

    return output_prompt


INSTRUCTION_TRANSLATE_CUDA = "You are an amazing CUDA Kernel Engineer. You will see a target pytorch implementation of a Model(), your job will be to translate it into CUDA."
INSTRUCTION_TRANSLATE_TRITON = "You are an amazing CUDA Kernel Engineer. You will see a target pytorch implementation of a Model(), your job will be to translate it into the Triton Language."
INSTRUCTION_TRANSLATE_PYTORCH_FUNC = "You are an amazing CUDA Kernel Engineer. You will see a target pytorch implementation of a Model(), your job will be to translate it into the Pytorch functional format."

def generate_translation_prompt(reference_code, translation_lang="cuda", input_lang="torch",**kwargs):
    """This can be used as many pipelines including:
    Pytorch -> PyFunc
    PyFunc (as reference_code) -> CUDA
    (from Sakana's AI CUDA ENGINEER)

    func_code = generate_translation_prompt(vanilla_torch_code, "pytorch_functional")
    # clean_code = clean(func_code)
    cuda_code = generate_translation_prompt(clean_code, "cuda")
    """
    output_prompt = ""
    appendix = ""
    if translation_lang == "cuda":
        output_prompt += INSTRUCTION_TRANSLATE_CUDA
        appendix += OUTPUT_FORMAT_CUDA
    elif translation_lang == "triton":
        output_prompt += INSTRUCTION_TRANSLATE_TRITON
    elif translation_lang == "pytorch_functional":
        output_prompt += INSTRUCTION_TRANSLATE_PYTORCH_FUNC
    else:
        raise Exception(f"The following Translation Lang is not supported yet: {translation_lang}")
    if input_lang == "torch":
        output_prompt += REF_CODE_TORCH.format(reference_code=reference_code)
    elif input_lang == "torch_cuda":
        output_prompt += CODE_TORCH_CUDA.format(reference_code=reference_code)
    else:
        print(f"[WARNING] Don't recognise input lang: {input_lang}")
        output_prompt += CODE_TORCH.format(reference_code=reference_code)

    output_prompt += appendix
    output_prompt += FINAL_INSTRUCTION

    return output_prompt


# NOTE: `get_compile_error_info`, `get_runtime_error_info`, `get_correctness_error_info`
# and `get_generated_code` are defined in `prompt_common` and imported above.


INSTRUCTION_DEBUG = "You are an amazing CUDA Kernel Engineer. You will see a target pytorch implementation and a buggy CUDA implementation. The problem is that you will see a CUDA implementation that does not compile. Your job is implement a bug-free version."
BUG_INFORMATION = """\nHere is some additional debugging information: 
```bug_info
{bug_info}
```"""

FINAL_INSTRUCTION_DEBUG = "\n\nNow implement a correct solution."

def generate_debug_compilation_prompt(sample, include_code_format=True, **kwargs):
    """
    Generates a prompt for debugging compilation
    """
    reference_code = sample["code"]
    # generation_code = get_generated_code(sample)

    # bug_info = get_compile_error_info(sample)

    try:
        generation_code = get_generated_code(sample)
    except Exception as e:
        print("[PROMPT FUNC] kb tts - error")
        print(e)
        generation_code = ""

    bug_info = get_compile_error_info(sample)
    
    output_prompt = ""
    output_prompt += INSTRUCTION_DEBUG
    output_prompt += REF_CODE_TORCH.format(reference_code=reference_code)
    output_prompt += BUG_CODE_TORCH_CUDA.format(reference_code=generation_code)
    if bug_info and not str(bug_info)=="nan":
        output_prompt += BUG_INFORMATION.format(bug_info=bug_info)
    if include_code_format:
        output_prompt += OUTPUT_FORMAT_CUDA
    output_prompt += FINAL_INSTRUCTION_DEBUG

    return output_prompt


INSTRUCTION_DEBUG_RUNTIME="You are an amazing CUDA Kernel Engineer. You will see a target pytorch implementation and a buggy CUDA implementation. The problem is that there is a runtime issue when running the CUDA implementation. Your job is to implement a bug-free version of the CUDA implementation."

def generate_debug_runtime_prompt(sample, include_code_format=True, **kwargs):
    """
    Generate prompt for when it compiled but fails during correctness check (i.e. runtime error)
    """
    reference_code = sample["code"]
    # generation_code = get_generated_code(sample)

    # bug_info = get_runtime_error_info(sample)

    try:
        generation_code = get_generated_code(sample)
    except Exception as e:
        print("[PROMPT FUNC] kb tts - error")
        print(e)
        generation_code = ""


    bug_info = get_runtime_error_info(sample)

    output_prompt = ""
    output_prompt += INSTRUCTION_DEBUG_RUNTIME
    output_prompt += REF_CODE_TORCH.format(reference_code=reference_code)
    output_prompt += BUG_CODE_TORCH_CUDA.format(reference_code=generation_code)
    if bug_info and not str(bug_info)=="nan":
        output_prompt += BUG_INFORMATION.format(bug_info=bug_info)
    if include_code_format:
        output_prompt += OUTPUT_FORMAT_CUDA
    output_prompt += FINAL_INSTRUCTION_DEBUG

    return output_prompt



INSTRUCTION_DEBUG_CORRECTNESS="You are an amazing CUDA Kernel Engineer. You will see a target pytorch implementation and a reference, but wrong CUDA implementation. The problem is that the output of the CUDA programme does not match the target pytorch implementation. Your job is to implement a version of the CUDA implementation that matches the output of the target pytorch implementation."

def generate_correctness_prompt(sample, include_code_format=False, **kwargs):
    """Generates a prompt from the reference code..."""
    reference_code = sample["code"]
    # generation_code = get_generated_code(sample)

    # bug_info = get_correctness_error_info(sample)

    try:
        generation_code = get_generated_code(sample)
    except Exception as e:
        print("[PROMPT FUNC] kb tts - error")
        print(e)
        generation_code = ""

    bug_info = get_correctness_error_info(sample)

    output_prompt = ""
    output_prompt += INSTRUCTION_DEBUG_CORRECTNESS
    output_prompt += REF_CODE_TORCH.format(reference_code=reference_code)
    output_prompt += BUG_CODE_TORCH_CUDA.format(reference_code=generation_code)
    if bug_info and not str(bug_info)=="nan":
        output_prompt += BUG_INFORMATION.format(bug_info=bug_info)
    if include_code_format:
        output_prompt += OUTPUT_FORMAT_CUDA
    output_prompt += FINAL_INSTRUCTION_DEBUG

    return output_prompt


INSTRUCTION_IMPROVE = "You are an amazing CUDA Kernel Engineer. You will see a target pytorch implementation and a reference CUDA implementation. Your job is to improve the {param_to_improve} of the reference CUDA Kernel."
PREVIOUS_SCORE = "\nThe {param_to_improve} of this implementation was: **{previous_score}** {measure}"
BASELINE_SCORE = "\nThe baseline {param_to_improve} you need to achieve at least is: **{baseline_score}** {measure}"

def generate_improvement_prompt(sample, param_to_improve="speed", include_code_format=True, **kwargs):
    """Generates a prompt from the reference code..."""

    if param_to_improve == "speed":
        measure = "milliseconds"
    elif param_to_improve == "memory":
        measure = "gigabytes"
    else:
        measure = ""

    reference_code = sample["code"]
    generation_code = get_generated_code(sample)

    previous_score = sample.get("runtime")
    baseline_score = sample.get("runtime_original")

    output_prompt = ""
    output_prompt += INSTRUCTION_IMPROVE.format(param_to_improve=param_to_improve)
    output_prompt += REF_CODE_TORCH.format(reference_code=reference_code)
    output_prompt += CODE_TORCH_CUDA.format(reference_code=generation_code)

    if previous_score and previous_score > 0:
        output_prompt += PREVIOUS_SCORE.format(param_to_improve=param_to_improve, previous_score=previous_score, measure=measure)
    if baseline_score and baseline_score > 0:
        output_prompt += BASELINE_SCORE.format(param_to_improve=param_to_improve, baseline_score=baseline_score, measure=measure)
    if include_code_format:
        output_prompt += OUTPUT_FORMAT_CUDA
    output_prompt += FINAL_INSTRUCTION

    return output_prompt


SINGLE_STAGE_IMPROVEMENT_INSTRUCTION = "You are an amazing CUDA Kernel Engineer. You will see a reference pytorch & CUDA implementation. Your job is to improve the code."

def generate_improvement_prompt_single_stage(sample,  include_code_format=True, case=None, **kwargs):
    """Generates a prompt from the reference code..."""

    reference_code = sample["code"]
    try:
        generation_code = get_generated_code(sample)
    except Exception as e:
        print("[PROMPT FUNC] kb tts - error")
        print(e)
        generation_code = ""


    if case == "compilation_error":
        bug_info = get_compile_error_info(sample)

    elif case == "runtime_error":
        bug_info = get_runtime_error_info(sample)

    elif case == "incorrect":
        bug_info = get_correctness_error_info(sample)

    elif case == "improve":
        bug_info = "All executed correct and output is correct. Speed-up is now needed."
    
    else:
        bug_info = None

    # previous_score = sample.get("runtime")
    # baseline_score = sample.get("runtime_original")
    # bug_info = sample.get("main_output", "")

    output_prompt = ""
    output_prompt += SINGLE_STAGE_IMPROVEMENT_INSTRUCTION
    output_prompt += REF_CODE_TORCH.format(reference_code=reference_code)
    output_prompt += CODE_TORCH_CUDA.format(reference_code=generation_code)

    if bug_info and not str(bug_info)=="nan":
        output_prompt += BUG_INFORMATION.format(bug_info=bug_info)

    if include_code_format:
        output_prompt += OUTPUT_FORMAT_CUDA
    output_prompt += FINAL_INSTRUCTION

    return output_prompt


def generate_kb_prompt(sample, **kwargs):
    """Official KernelBench Prompt.

    ``backend`` and ``precision`` may be supplied by the task source (for
    example ``backend="triton"`` or ``precision="bf16"``); they default to the
    historical CUDA/fp32 combination.
    """
    reference_code = sample["code"]

    baseline_prompt = get_prompt_for_backend(
            ref_arch_src=reference_code,
            backend=sample.get("backend") or kwargs.get("backend", "cuda"),
            option=sample.get("prompt_option") or kwargs.get("option", "one_shot"),
            precision=sample.get("precision") or kwargs.get("precision", "fp32"),
            # GPU platform agnostic for baseline
        )

    return baseline_prompt

def generate_kb_tts_prompt(sample, case, multi_stage=False, version="v1", **kwargs):
    """ (more or less) Official KB TTS Prompt"""
    reference_code = sample["code"]
    try:
        generation_code = get_generated_code(sample)
    except Exception as e:
        print("[PROMPT FUNC] kb tts - error")
        print(e)
        generation_code = ""


    if case == "compilation_error":
        bug_info = get_compile_error_info(sample)

    elif case == "runtime_error":
        bug_info = get_runtime_error_info(sample)

    elif case == "incorrect":
        bug_info = get_correctness_error_info(sample)
    
    else:
        bug_info = None

    score = None
    if case == "improve":
        previous_score = sample.get("runtime")
        baseline_score = sample.get("runtime_original")
        EPSILON = 1e-8
        # Missing, NaN or non-positive timings must not leak an UnboundLocalError
        # into prompt construction; the template renders a generic message instead.
        try:
            if (
                previous_score is not None
                and baseline_score is not None
                and float(previous_score) > 0
                and float(baseline_score) > 0
            ):
                score = float(baseline_score) / (float(previous_score) + EPSILON)
        except (TypeError, ValueError):
            score = None

    if multi_stage:
        prompt = get_prompt_kb_tts_multi_stage(reference_code, generation_code, case=case, error_message=bug_info, score=score, version=version, **kwargs)

    else:
        prompt = get_prompt_kb_tts(reference_code, generation_code, case=case, error_message=bug_info, score=score, **kwargs)

    return prompt


# def generate_kb_prompt(sample,**kwargs):
#     """Official KernelBench Prompt"""
#     reference_code = sample["code"]

#     baseline_prompt = get_prompt_for_backend(
#             ref_arch_src=ref_arch_src,
#             backend="cuda",
#             option="one_shot",
#             precision="fp32",
#             # GPU platform agnostic for baseline
#         )

def choose_prompt(sample, trial, prompt_type="normal", run_clean_trial=False):
    """Create a prompt func based on the inputs...

    Facade over :func:`robust_kernelbench.agent.prompt_common.choose_prompt`.  The decision
    table (which failure gets which repair prompt) lives in `prompt_common`; this
    module only supplies the template functions it resolves against.

    Returns ``(prompt_func, prompt_category)``.
    """
    from robust_kernelbench import prompt_common

    return prompt_common.choose_prompt(
        sample,
        trial=trial,
        prompt_type=prompt_type,
        run_clean_trial=run_clean_trial,
        module=sys.modules[__name__],
    )
