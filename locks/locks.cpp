#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <pthread.h>

using std::cerr;
using std::cout;
using std::endl;

using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::duration_cast;
using std::chrono::microseconds;
using std::chrono::milliseconds;

#ifndef N
#define N (10000000)
#endif
#ifndef NUM_THREADS
#define NUM_THREADS (8)
#endif
// Shared variables
uint64_t var1 = 0, var2 = (N * NUM_THREADS + 1);


// Abstract base class
class LockBase {
public:
  // Pure virtual function
  virtual void acquire(uint16_t tid) = 0;
  virtual void release(uint16_t tid) = 0;
  static inline bool cas(volatile uint32_t *addr, uint32_t oldVal, uint32_t newVal) {
    unsigned char result;
    asm volatile(
    "lock cmpxchgl %3, %0 \n sete %1"
    : "+m"(*addr), "=q"(result), "+a"(oldVal) 
    : "r"(newVal)
    : "memory", "cc"
  );
    return result;
  }
  static inline uint32_t fai(volatile uint32_t* addr){
    uint32_t one = 1;
    asm volatile(
    "lock xaddl %0, %1"
    :"+r"(one), "+m"(*addr)
    :
    :"memory", "cc"
    );
    return one;
  }
  static inline void backoff(){
    asm volatile("pause");
  }
};

typedef struct thr_args {
  uint16_t m_id;
  LockBase* m_lock;
} ThreadArgs;

/** Use pthread mutex to implement lock routines */
class PthreadMutex : public LockBase {
public:
  void acquire(uint16_t tid) override { pthread_mutex_lock(&lock); }
  void release(uint16_t tid) override { pthread_mutex_unlock(&lock); }

private:
  pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
};

class FilterLock : public LockBase {
public:
  void acquire(std::uint16_t tid) override {
    for(uint16_t i = 1; i<NUM_THREADS; i++){
      level[tid].v = i; 
      victim[i].v = tid;
      asm volatile("mfence":::"memory");
      std::uint32_t access = 1; 
      while(victim[i].v == tid && conflict(tid,i)){
        for(int i = 0; i<access; i++) backoff();
        access*=2;
      };
      asm volatile(""::: "memory");
    }
  }
  void release(std::uint16_t tid) override {
    asm volatile("":::"memory");
    level[tid].v = 0; 
  }
  FilterLock() {}
  ~FilterLock() {}
private:
  inline static struct alignas(64) { volatile std::uint32_t v; } level[NUM_THREADS] = {};
  inline static struct alignas(64) { volatile std::uint32_t v; } victim[NUM_THREADS] = {};
  inline static bool conflict(uint16_t myID, uint32_t myLevel){
    for(std::uint16_t i = 0; i<NUM_THREADS; i++) if(i!=myID && level[i].v>=myLevel) return true;
    return false;
  }
};

class BakeryLock : public LockBase {
public:
  void acquire(std::uint16_t tid) override {
    entering[tid] = 1; asm volatile("mfence" ::: "memory");

    std::uint32_t mx = 0;
    for (std::uint16_t k = 0; k < NUM_THREADS; ++k) {
      std::uint32_t t = number[k];
      if (t > mx) mx = t;
    }
    number[tid] = mx + 1; asm volatile("mfence" ::: "memory");
    entering[tid] = 0;     asm volatile("mfence" ::: "memory");

    const std::uint32_t my = number[tid];

    for (std::uint16_t k = 0; k < NUM_THREADS; ++k) {
      if (k == tid) continue;
      while (entering[k]) backoff(); 
      while (number[k] != 0 && (number[k] < my || (number[k] == my && k < tid))) backoff();
      
    }
    asm volatile("" ::: "memory");
  }

  void release(std::uint16_t i) override {
    asm volatile("" ::: "memory");
    number[i] = 0;
  }

private:
  inline static volatile std::uint32_t entering[NUM_THREADS] = {};
  inline static volatile std::uint32_t number[NUM_THREADS] = {};
};

class SpinLock : public LockBase {
public:
  
  void acquire(std::uint16_t tid) override {
    (void)(tid);
    std::uint32_t access = 1; 
    while(true){
      while(lock!=0) backoff();
      if(cas(&lock,0,1)) break;
      for(int i = 0; i<access; i++) backoff();
      if(access<<1 <= 1<<12) access<<=1;
    }
  }
  void release(std::uint16_t tid) override {
    (void)(tid);
    asm volatile("" ::: "memory"); 
    lock = 0;
  }

  SpinLock() {}
  ~SpinLock() {}
private: 
  volatile std::uint32_t lock = 0;
};

class TicketLock : public LockBase {
public:
  void acquire(std::uint16_t tid) override {
    (void)(tid);
    std::uint32_t myTicket = fai(&ticketNumber);
    std::uint32_t spins = 0; 
    while(myTicket!=servingNumber){
      backoff();
      if((++spins & 0X3FF) == 0) sched_yield();
    }
    asm volatile("":::"memory");
  }
  void release(std::uint16_t tid) override {
    (void)(tid);
    asm volatile("":::"memory");
    fai(&servingNumber);
    
  }
  alignas(64) inline static volatile std::uint32_t ticketNumber = 0;
  alignas(64) inline static volatile std::uint32_t servingNumber = 0;
  TicketLock() {}
  ~TicketLock() {}
};



class ArrayQLock : public LockBase {
  static constexpr std::uint32_t QLEN = NUM_THREADS * 2;
  alignas(64) inline static volatile std::uint32_t tail = 0;
  inline static struct alignas(64) { volatile std::uint32_t v; } flag[QLEN] = {};
  inline static uint16_t myslot[NUM_THREADS] = {};

public:
  ArrayQLock() {
    tail = 0;
    for (std::uint32_t i = 0; i < QLEN; ++i) flag[i].v= 0;
    flag[0].v = 1;
  }
  void acquire(std::uint16_t tid) override {
    std::uint32_t s = fai(&tail) % QLEN;
    myslot[tid] = static_cast<uint16_t>(s);
    std::uint32_t spins = 0;
    while (!flag[s].v) {
      backoff();
      if ((++spins & 0x3FF) == 0) { sched_yield(); }
    }
    asm volatile("" ::: "memory");
  }
  void release(std::uint16_t tid) override {
    asm volatile("" ::: "memory");
    uint32_t s = myslot[tid];
    flag[s].v = 0;
    flag[(s + 1) % QLEN].v = 1;
  }
};

/** Estimate the time taken */
std::atomic_uint64_t sync_time = 0;

inline void critical_section() {
  var1++;
  var2--;
}

/** Sync threads at the start to maximize contention */
pthread_barrier_t g_barrier;

void* thrBody(void* arguments) {
  ThreadArgs* tmp = static_cast<ThreadArgs*>(arguments);
  if (false) {
    cout << "Thread id: " << tmp->m_id << " starting\n";
  }

  // Wait for all other producer threads to launch before proceeding.
  pthread_barrier_wait(&g_barrier);

  HRTimer start = HR::now();
  for (int i = 0; i < N; i++) {
    tmp->m_lock->acquire(tmp->m_id);
    critical_section();
    tmp->m_lock->release(tmp->m_id);
  }
  HRTimer end = HR::now();
  auto duration = duration_cast<milliseconds>(end - start).count();

  // A barrier is not required here
  sync_time.fetch_add(duration);
  pthread_exit(NULL);
}

int main() {
  int error = pthread_barrier_init(&g_barrier, NULL, NUM_THREADS);
  if (error != 0) {
    cerr << "Error in barrier init.\n";
    exit(EXIT_FAILURE);
  }

  pthread_attr_t attr;
  pthread_attr_init(&attr);
  pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_JOINABLE);

  pthread_t tid[NUM_THREADS];
  ThreadArgs args[NUM_THREADS] = {{0}};
  LockBase* lock_obj;
  uint16_t i = 0;
  void* status;
  lock_obj = new PthreadMutex();
    
    while (i < NUM_THREADS) {
      args[i].m_id = i;
      args[i].m_lock = lock_obj;

      error = pthread_create(&tid[i], &attr, thrBody, (void*)(args + i));
      if (error != 0) {
        cerr << "\nThread cannot be created : " << strerror(error) << "\n";
        exit(EXIT_FAILURE);
      }
      i++;
    }

    i = 0;
    
    while (i < NUM_THREADS) {
      error = pthread_join(tid[i], &status);
      if (error) {
        cerr << "ERROR: return code from pthread_join() is " << error << "\n";
        exit(EXIT_FAILURE);
      }
      i++;
    }

    assert(var1 == N * NUM_THREADS && var2 == 1);
    // cout << "Var1: " << var1 << "\tVar2: " << var2 << "\n";
    cout << "Pthread mutex: Time taken (us): " << sync_time << "\n";
  

// Filter lock
    var1 = 0;
    var2 = (N * NUM_THREADS + 1);
    sync_time.store(0);

    lock_obj = new FilterLock();
    i = 0;
    while (i < NUM_THREADS) {
      args[i].m_id = i;
      args[i].m_lock = lock_obj;

      error = pthread_create(&tid[i], &attr, thrBody, (void*)(args + i));
      if (error != 0) {
        printf("\nThread cannot be created : [%s]", strerror(error));
        exit(EXIT_FAILURE);
      }
      i++;
    }

    i = 0;
    while (i < NUM_THREADS) {
      error = pthread_join(tid[i], &status);
      if (error) {
        printf("ERROR: return code from pthread_join() is %d\n", error);
        exit(EXIT_FAILURE);
      }
      i++;
    }

    cout << "Var1: " << var1 << "\tVar2: " << var2 << "\n";
    // assert(var1 == N * NUM_THREADS && var2 == 1);
    cout << "Filter lock: Time taken (us): " << sync_time << "\n";
  

// Bakery lock
    var1 = 0;
    var2 = (N * NUM_THREADS + 1);
    sync_time.store(0);

    lock_obj = new BakeryLock();
    i = 0;
    while (i < NUM_THREADS) {
      args[i].m_id = i;
      args[i].m_lock = lock_obj;

      error = pthread_create(&tid[i], &attr, thrBody, (void*)(args + i));
      if (error != 0) {
        printf("\nThread cannot be created : [%s]", strerror(error));
        exit(EXIT_FAILURE);
      }
      i++;
    }

    i = 0;
    while (i < NUM_THREADS) {
      error = pthread_join(tid[i], &status);
      if (error) {
        printf("ERROR: return code from pthread_join() is %d\n", error);
        exit(EXIT_FAILURE);
      }
      i++;
    }

    cout << "Var1: " << var1 << "\tVar2: " << var2 << "\n";
    // assert(var1 == N * NUM_THREADS && var2 == 1);
    cout << "Bakery lock: Time taken (us): " << sync_time << "\n";

  // Spin lock
var1 = 0;
    var2 = (N * NUM_THREADS + 1);
    sync_time.store(0);

    lock_obj = new SpinLock();
    i = 0;
    while (i < NUM_THREADS) {
      args[i].m_id = i;
      args[i].m_lock = lock_obj;

      error = pthread_create(&tid[i], &attr, thrBody, (void*)(args + i));
      if (error != 0) {
        printf("\nThread cannot be created : [%s]", strerror(error));
        exit(EXIT_FAILURE);
      }
      i++;
    }

    i = 0;
    while (i < NUM_THREADS) {
      error = pthread_join(tid[i], &status);
      if (error) {
        printf("ERROR: return code from pthread_join() is %d\n", error);
        exit(EXIT_FAILURE);
      }
      i++;
    }

    cout << "Var1: " << var1 << "\tVar2: " << var2 << "\n";
    // assert(var1 == N * NUM_THREADS && var2 == 1);
    cout << "Spin lock: Time taken (us): " << sync_time << "\n";

  // Ticket lock
 var1 = 0;
    var2 = (N * NUM_THREADS + 1);
    sync_time.store(0);

    lock_obj = new TicketLock();
    i = 0;
    while (i < NUM_THREADS) {
      args[i].m_id = i;
      args[i].m_lock = lock_obj;

      error = pthread_create(&tid[i], &attr, thrBody, (void*)(args + i));
      if (error != 0) {
        printf("\nThread cannot be created : [%s]", strerror(error));
        exit(EXIT_FAILURE);
      }
      i++;
    }

    i = 0;
    while (i < NUM_THREADS) {
      error = pthread_join(tid[i], &status);
      if (error) {
        printf("ERROR: return code from pthread_join() is %d\n", error);
        exit(EXIT_FAILURE);
      }
      i++;
    }

    cout << "Var1: " << var1 << "\tVar2: " << var2 << "\n";
    // assert(var1 == N * NUM_THREADS && var2 == 1);
    cout << "Ticket lock: Time taken (us): " << sync_time << "\n";

  // Array Q lock
   var1 = 0;
    var2 = (N * NUM_THREADS + 1);
    sync_time.store(0);

    lock_obj = new ArrayQLock();
    i = 0;
    while (i < NUM_THREADS) {
      args[i].m_id = i;
      args[i].m_lock = lock_obj;

      error = pthread_create(&tid[i], &attr, thrBody, (void*)(args + i));
      if (error != 0) {
        printf("\nThread cannot be created : [%s]", strerror(error));
        exit(EXIT_FAILURE);
      }
      i++;
    }

    i = 0;
    while (i < NUM_THREADS) {
      error = pthread_join(tid[i], &status);
      if (error) {
        printf("ERROR: return code from pthread_join() is %d\n", error);
        exit(EXIT_FAILURE);
      }
      i++;
    }

    cout << "Var1: " << var1 << "\tVar2: " << var2 << "\n";
    // assert(var1 == N * NUM_THREADS && var2 == 1);
    cout << "Array Q lock: Time taken (us): " << sync_time << "\n";
  

  pthread_barrier_destroy(&g_barrier);
  pthread_attr_destroy(&attr);

  pthread_exit(NULL);
}
