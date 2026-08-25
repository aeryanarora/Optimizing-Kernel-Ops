#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <pthread.h>
#include <queue>
#include <string>
#include <vector>

using std::cerr;
using std::cout;
using std::endl;
using std::ios;

struct t_data { uint32_t tid; };

std::queue<std::string> shared_pq;
pthread_mutex_t pq_mutex = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t line_count_mutex = PTHREAD_MUTEX_INITIALIZER;

int MAX_THREADS = 5; // kept, updated from argv

struct alignas(64) Padded64 { uint64_t v; Padded64(): v(0) {} };

struct word_tracker {
  std::vector<Padded64> word_count;        
  uint64_t total_lines_processed = 0;
  uint64_t total_words_processed = 0;
  pthread_mutex_t word_count_mutex = PTHREAD_MUTEX_INITIALIZER;
} tracker;

void* thread_runner(void*);

void print_usage(char* prog_name) {
  cerr << "usage: " << prog_name << " <producer count> <input file>\n";
  std::exit(EXIT_FAILURE);
}

void print_counters() {
  for (int id = 0; id < MAX_THREADS; ++id) {
    cout << "Thread " << id << " counter : " << tracker.word_count[(size_t)id].v << '\n';
  }
}

void fill_producer_buffer(std::string& input) {
  std::ifstream input_file(input, ios::in);
  if (!input_file.is_open()) {
    cerr << "Error opening the top-level input file!" << endl;
    std::exit(EXIT_FAILURE);
  }
  std::filesystem::path p(input);
  std::string line;
  while (std::getline(input_file, line)) {
    if (line.empty()) continue;
    shared_pq.push((p.parent_path() / line).string());
  }
}

static inline uint64_t count_tokens_space_only(const std::string& s) {
  uint64_t cnt = 0;
  bool in_tok = false;
  for (char c : s) {
    if (c != ' ') { if (!in_tok) { in_tok = true; ++cnt; } }
    else { in_tok = false; }
  }
  return cnt;
}

int main(int argc, char* argv[]) {
  if (argc != 3) print_usage(argv[0]);

  int thread_count = std::strtol(argv[1], nullptr, 10);
  if (thread_count <= 0) print_usage(argv[0]);
  MAX_THREADS = thread_count;

  std::string input = argv[2];
  fill_producer_buffer(input);

  tracker.word_count.assign((size_t)thread_count, Padded64{});
  tracker.total_lines_processed = 0;
  tracker.total_words_processed = 0;

  std::vector<pthread_t> threads_worker((size_t)thread_count);
  std::vector<t_data> args_array((size_t)thread_count);

  for (int i = 0; i < thread_count; ++i) {
    args_array[(size_t)i].tid = (uint32_t)i;
    pthread_create(&threads_worker[(size_t)i], nullptr, thread_runner, (void*)&args_array[(size_t)i]);
  }
  for (int i = 0; i < thread_count; ++i) {
    pthread_join(threads_worker[(size_t)i], nullptr);
  }

  print_counters();
  cout << "Total words processed : " << tracker.total_words_processed << "\n";
  cout << "Total lines processed : " << tracker.total_lines_processed << "\n";
  return EXIT_SUCCESS;
}

void* thread_runner(void* th_args) {
  auto* args = (t_data*)th_args;
  uint32_t thread_id = args->tid;

  std::string fileName;
  pthread_mutex_lock(&pq_mutex);
  if (shared_pq.empty()) {
    pthread_mutex_unlock(&pq_mutex);
    pthread_exit(nullptr);
  }
  fileName = std::move(shared_pq.front());
  shared_pq.pop();
  pthread_mutex_unlock(&pq_mutex);

  std::ifstream input_file(fileName.c_str(), ios::in);
  if (!input_file.is_open()) {
    cerr << "Error opening input file from a thread: " << fileName << endl;
    pthread_exit(nullptr);
  }


  static thread_local char iobuf[1 << 16];
  input_file.rdbuf()->pubsetbuf(iobuf, sizeof(iobuf));

  std::string line;
  while (std::getline(input_file, line)) {

    pthread_mutex_lock(&line_count_mutex);
    tracker.total_lines_processed++;
    pthread_mutex_unlock(&line_count_mutex);

    uint64_t w = count_tokens_space_only(line);
    tracker.word_count[(size_t)thread_id].v += w;
    
    pthread_mutex_lock(&tracker.word_count_mutex);
    tracker.total_words_processed += w;
    pthread_mutex_unlock(&tracker.word_count_mutex);
  }

  input_file.close();
  pthread_exit(nullptr);
}
