gufo_qwen3_asr_register_tests()

add_test(NAME gufo_transcribe_help COMMAND gufo transcribe --help)
set_tests_properties(gufo_transcribe_help PROPERTIES
  LABELS "cpu;server;cli;qwen3-asr")

add_test(NAME gufo_serve_asr_help COMMAND gufo serve asr --help)
set_tests_properties(gufo_serve_asr_help PROPERTIES
  LABELS "cpu;server;cli;qwen3-asr")

gufo_hosted_model_tests(qwen3_asr_config_test qwen3_asr_audio_api_test)
