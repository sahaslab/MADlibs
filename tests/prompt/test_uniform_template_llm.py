from madlibs.prompt.uniform_template_llm import UniformTemplateLLM


def test_uniform_template_llm():
    temp = UniformTemplateLLM()
    prompts = temp.get_prompts(n_prompts=2, seed=None)
    assert len(prompts) == 2