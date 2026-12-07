add_subdirectory(tests/models/embedding_gemma2)

add_test(NAME gufo_serve_embedding_help COMMAND gufo serve embedding --help)
set_tests_properties(gufo_serve_embedding_help PROPERTIES
  LABELS "cpu;server;cli;embedding-gemma2")

gufo_hosted_model_tests(embedding_gemma2_config_test embedding_gemma2_embeddings_api_test
  embedding_gemma2_image_processor_test embedding_gemma2_batch_scheduler_test)
