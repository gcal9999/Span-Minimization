/*
  Randomized online span-minimization algorithm from Theorem 1.

  This program uses only the C++ standard library.

  Compile on Ubuntu:

      g++ -std=c++17 -O2 -Wall -Wextra -pedantic \
          span_scheduler.cpp -o span_scheduler

  Run:

      ./span_scheduler input.txt output.txt

  or, for a reproducible random choice:

      ./span_scheduler input.txt output.txt 12345

  The optional third argument is an unsigned integer random seed.

  Input format:

      n
      r_1  p_1  d_1
      r_2  p_2  d_2
      ...
      r_n  p_n  d_n

  Times may be integers or decimal numbers.  Every job must satisfy

      p_j > 0  and  r_j + p_j <= d_j.

  Jobs are numbered 1,...,n in their input order.  The program sorts a list
  of job IDs by release time only to simulate the online arrival stream.  Its
  scheduling decisions use only jobs that have already been released.

  The output contains:

    * the random value y and the seed;
    * the charged span of the flag intervals;
    * the actual span of the job execution intervals;
    * every flag interval;
    * the execution interval assigned to every job.

  Interpretation of a flag interval:

      A flag interval is an activation/reservation interval.  Each job still
      executes for exactly its own processing time inside that interval.

  Created by ChatGPT pro with prodding from Gruia Calinescu August 2026
*/

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <string>
#include <vector>

enum JobStatus {
    UNRELEASED,
    WAITING,
    SCHEDULED
};

struct Job {
    int id;
    double release;
    double processing;
    double deadline;
    double starting_deadline;

    JobStatus status;
    double execution_start;
    double execution_end;
    int flag_index;       // 1-based index of the accepting flag interval.
    bool is_flag_job;
};

struct FlagInterval {
    int index;            // 1-based.
    int flag_job_id;      // 1-based job ID.
    double start;
    double end;
    double length;
};

struct HeapEntry {
    double key;
    int job_index;        // 0-based index into the jobs vector.
};

// std::priority_queue is a max-heap by default.  This comparator makes it a
// min-heap, with the input job ID used as a deterministic tie breaker.
struct MinHeapCompare {
    bool operator()(const HeapEntry& a, const HeapEntry& b) const {
        if (a.key != b.key) {
            return a.key > b.key;
        }
        return a.job_index > b.job_index;
    }
};

struct Segment {
    double start;
    double end;
};

typedef std::priority_queue<HeapEntry,
                            std::vector<HeapEntry>,
                            MinHeapCompare> MinHeap;

// Remove heap entries belonging to jobs that have already been scheduled.
// This is the standard lazy-deletion technique.
static void cleanHeap(MinHeap& heap, const std::vector<Job>& jobs) {
    while (!heap.empty() &&
           jobs[heap.top().job_index].status != WAITING) {
        heap.pop();
    }
}

// B_y(p) = exp(y + ceil(log(p) - y)).
// The small corrective loops protect against ordinary floating-point rounding.
static double roundedLength(double processing, double y) {
    double exponent_number = std::ceil(std::log(processing) - y);
    double length = std::exp(exponent_number + y);

    // Make sure the returned interval is never shorter than the job.
    while (length < processing) {
        exponent_number += 1.0;
        length = std::exp(exponent_number + y);
    }

    // Correct a possible one-bucket overshoot caused by rounding in log/exp.
    while (true) {
        const double previous = std::exp(exponent_number - 1.0 + y);
        if (previous >= processing) {
            exponent_number -= 1.0;
            length = previous;
        } else {
            break;
        }
    }

    return length;
}

// Flag endpoints are strictly increasing.  Return the first flag interval
// whose endpoint is at least target, or -1 if there is no such interval.
static int earliestFittingFlag(const std::vector<FlagInterval>& flags,
                               double target) {
    int left = 0;
    int right = static_cast<int>(flags.size());

    while (left < right) {
        const int middle = left + (right - left) / 2;
        if (flags[middle].end >= target) {
            right = middle;
        } else {
            left = middle + 1;
        }
    }

    if (left == static_cast<int>(flags.size())) {
        return -1;
    }
    return left;
}

// Compute the length of the union of a list of intervals.
static double unionLength(std::vector<Segment> segments) {
    if (segments.empty()) {
        return 0.0;
    }

    std::sort(segments.begin(), segments.end(),
              [](const Segment& a, const Segment& b) {
                  if (a.start != b.start) {
                      return a.start < b.start;
                  }
                  return a.end < b.end;
              });

    double total = 0.0;
    double current_start = segments[0].start;
    double current_end = segments[0].end;

    for (std::size_t i = 1; i < segments.size(); ++i) {
        if (segments[i].start <= current_end) {
            if (segments[i].end > current_end) {
                current_end = segments[i].end;
            }
        } else {
            total += current_end - current_start;
            current_start = segments[i].start;
            current_end = segments[i].end;
        }
    }

    total += current_end - current_start;
    return total;
}

// A very small self-contained pseudo-random generator.  It is not intended for
// cryptography; it only provides the one random value required by the algorithm.
static double chooseRandomY(unsigned long long seed) {
    unsigned long long state = seed;
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;

    // Use the upper 53 bits to obtain a double in [0,1).
    const unsigned long long bits = state >> 11;
    return static_cast<double>(bits) / 9007199254740992.0;
}

static bool parseSeed(const char* text, unsigned long long& seed) {
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (text[0] == '\0' || end == nullptr || *end != '\0') {
        return false;
    }
    seed = value;
    return true;
}

int main(int argc, char* argv[]) {
    if (argc != 3 && argc != 4) {
        std::cerr << "Usage: " << argv[0]
                  << " input.txt output.txt [optional_seed]\n";
        return 1;
    }

    const std::string input_name = argv[1];
    const std::string output_name = argv[2];

    unsigned long long seed =
        static_cast<unsigned long long>(std::time(nullptr));
    if (argc == 4 && !parseSeed(argv[3], seed)) {
        std::cerr << "Error: the seed must be an unsigned integer.\n";
        return 1;
    }

    std::ifstream input(input_name.c_str());
    if (!input) {
        std::cerr << "Error: cannot open input file: " << input_name << "\n";
        return 1;
    }

    long long number_of_jobs_long = 0;
    if (!(input >> number_of_jobs_long) || number_of_jobs_long < 0 ||
        number_of_jobs_long >
            static_cast<long long>(std::numeric_limits<int>::max())) {
        std::cerr << "Error: invalid number of jobs.\n";
        return 1;
    }

    const int number_of_jobs = static_cast<int>(number_of_jobs_long);
    std::vector<Job> jobs(number_of_jobs);

    for (int i = 0; i < number_of_jobs; ++i) {
        double release = 0.0;
        double processing = 0.0;
        double deadline = 0.0;

        if (!(input >> release >> processing >> deadline)) {
            std::cerr << "Error: could not read job " << (i + 1) << ".\n";
            return 1;
        }

        if (!std::isfinite(release) || !std::isfinite(processing) ||
            !std::isfinite(deadline)) {
            std::cerr << "Error: job " << (i + 1)
                      << " contains a non-finite value.\n";
            return 1;
        }

        if (processing <= 0.0) {
            std::cerr << "Error: job " << (i + 1)
                      << " must have positive processing time.\n";
            return 1;
        }

        if (release + processing > deadline) {
            std::cerr << "Error: job " << (i + 1)
                      << " is infeasible because release + processing > "
                      << "deadline.\n";
            return 1;
        }

        jobs[i].id = i + 1;
        jobs[i].release = release;
        jobs[i].processing = processing;
        jobs[i].deadline = deadline;
        jobs[i].starting_deadline = deadline - processing;
        jobs[i].status = UNRELEASED;
        jobs[i].execution_start = 0.0;
        jobs[i].execution_end = 0.0;
        jobs[i].flag_index = -1;
        jobs[i].is_flag_job = false;
    }

    // Reject extra non-whitespace input.  This often catches a mistaken n.
    std::string extra_text;
    if (input >> extra_text) {
        std::cerr << "Error: extra data appears after the last job.\n";
        return 1;
    }

    const double y = chooseRandomY(seed);

    // The release-order array simulates jobs arriving online.
    std::vector<int> release_order(number_of_jobs);
    for (int i = 0; i < number_of_jobs; ++i) {
        release_order[i] = i;
    }
    std::sort(release_order.begin(), release_order.end(),
              [&jobs](int a, int b) {
                  if (jobs[a].release != jobs[b].release) {
                      return jobs[a].release < jobs[b].release;
                  }
                  return jobs[a].id < jobs[b].id;
              });

    MinHeap starting_deadline_heap;
    MinHeap processing_time_heap;
    std::vector<FlagInterval> flags;

    int next_release_position = 0;
    int scheduled_jobs = 0;
    const double infinity = std::numeric_limits<double>::infinity();

    while (scheduled_jobs < number_of_jobs) {
        cleanHeap(starting_deadline_heap, jobs);

        double next_release_time = infinity;
        if (next_release_position < number_of_jobs) {
            next_release_time =
                jobs[release_order[next_release_position]].release;
        }

        double next_starting_deadline = infinity;
        if (!starting_deadline_heap.empty()) {
            next_starting_deadline = starting_deadline_heap.top().key;
        }

        const double current_time =
            std::min(next_release_time, next_starting_deadline);

        if (!std::isfinite(current_time)) {
            std::cerr << "Internal error: unscheduled jobs remain, but there "
                      << "is no next event.\n";
            return 1;
        }

        // Process all releases at current_time before deadline events at the
        // same time.
        while (next_release_position < number_of_jobs) {
            const int job_index = release_order[next_release_position];
            Job& job = jobs[job_index];

            if (job.release != current_time) {
                break;
            }

            const double required_endpoint =
                current_time + job.processing;
            const int fitting_flag =
                earliestFittingFlag(flags, required_endpoint);

            if (fitting_flag >= 0) {
                job.status = SCHEDULED;
                job.execution_start = current_time;
                job.execution_end = required_endpoint;
                job.flag_index = fitting_flag + 1;
                job.is_flag_job = false;
                ++scheduled_jobs;
            } else {
                job.status = WAITING;
                starting_deadline_heap.push(
                    HeapEntry{job.starting_deadline, job_index});
                processing_time_heap.push(
                    HeapEntry{job.processing, job_index});
            }

            ++next_release_position;
        }

        cleanHeap(starting_deadline_heap, jobs);

        // There may be several flag events at the same time.  The first flag
        // interval can schedule some jobs with the same starting deadline;
        // any larger jobs that remain waiting generate later flag intervals.
        while (!starting_deadline_heap.empty() &&
               starting_deadline_heap.top().key <= current_time) {
            const HeapEntry flag_entry = starting_deadline_heap.top();
            starting_deadline_heap.pop();

            const int flag_job_index = flag_entry.job_index;
            Job& flag_job = jobs[flag_job_index];
            if (flag_job.status != WAITING) {
                cleanHeap(starting_deadline_heap, jobs);
                continue;
            }

            const double length = roundedLength(flag_job.processing, y);
            const double endpoint = current_time + length;

            // The theory proves strict endpoint growth.  Treat a violation as
            // an internal/numerical error rather than silently changing the
            // mathematical algorithm.
            if (!flags.empty() && endpoint <= flags.back().end) {
                std::cerr << "Numerical error: flag endpoints did not "
                          << "increase strictly.\n";
                return 1;
            }

            FlagInterval new_flag;
            new_flag.index = static_cast<int>(flags.size()) + 1;
            new_flag.flag_job_id = flag_job.id;
            new_flag.start = current_time;
            new_flag.end = endpoint;
            new_flag.length = length;
            flags.push_back(new_flag);

            flag_job.is_flag_job = true;

            cleanHeap(processing_time_heap, jobs);
            while (!processing_time_heap.empty() &&
                   processing_time_heap.top().key <= length) {
                const HeapEntry accepted_entry =
                    processing_time_heap.top();
                processing_time_heap.pop();

                Job& accepted_job = jobs[accepted_entry.job_index];
                if (accepted_job.status != WAITING) {
                    cleanHeap(processing_time_heap, jobs);
                    continue;
                }

                accepted_job.status = SCHEDULED;
                accepted_job.execution_start = current_time;
                accepted_job.execution_end =
                    current_time + accepted_job.processing;
                accepted_job.flag_index = new_flag.index;
                ++scheduled_jobs;

                cleanHeap(processing_time_heap, jobs);
            }

            // The flag job must fit its own rounded interval.
            if (flag_job.status != SCHEDULED) {
                std::cerr << "Internal error: a flag job was not accepted by "
                          << "its own interval.\n";
                return 1;
            }

            cleanHeap(starting_deadline_heap, jobs);
        }
    }

    std::vector<Segment> flag_segments;
    flag_segments.reserve(flags.size());
    for (std::size_t i = 0; i < flags.size(); ++i) {
        flag_segments.push_back(Segment{flags[i].start, flags[i].end});
    }

    std::vector<Segment> execution_segments;
    execution_segments.reserve(jobs.size());
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        execution_segments.push_back(
            Segment{jobs[i].execution_start, jobs[i].execution_end});
    }

    const double charged_flag_span = unionLength(flag_segments);
    const double actual_execution_span = unionLength(execution_segments);

    std::ofstream output(output_name.c_str());
    if (!output) {
        std::cerr << "Error: cannot open output file: " << output_name << "\n";
        return 1;
    }

    output << std::setprecision(17);
    output << "RANDOMIZED ONLINE SPAN-MINIMIZATION SCHEDULE\n";
    output << "seed " << seed << "\n";
    output << "random_y " << y << "\n";
    output << "number_of_jobs " << number_of_jobs << "\n";
    output << "number_of_flag_intervals " << flags.size() << "\n";
    output << "charged_flag_span " << charged_flag_span << "\n";
    output << "actual_execution_span " << actual_execution_span << "\n";
    output << "\n";

    output << "FLAG_INTERVALS\n";
    output << "flag_index flag_job_id start end length\n";
    for (std::size_t i = 0; i < flags.size(); ++i) {
        output << flags[i].index << ' '
               << flags[i].flag_job_id << ' '
               << flags[i].start << ' '
               << flags[i].end << ' '
               << flags[i].length << '\n';
    }
    output << "\n";

    output << "JOB_SCHEDULE\n";
    output << "job_id release processing deadline starting_deadline "
           << "execution_start execution_end flag_index is_flag_job\n";
    for (int i = 0; i < number_of_jobs; ++i) {
        const Job& job = jobs[i];
        output << job.id << ' '
               << job.release << ' '
               << job.processing << ' '
               << job.deadline << ' '
               << job.starting_deadline << ' '
               << job.execution_start << ' '
               << job.execution_end << ' '
               << job.flag_index << ' '
               << (job.is_flag_job ? 1 : 0) << '\n';
    }

    if (!output) {
        std::cerr << "Error while writing output file: " << output_name << "\n";
        return 1;
    }

    std::cout << "Schedule written to " << output_name << "\n";
    std::cout << "Random y = " << std::setprecision(17) << y << "\n";
    std::cout << "Charged flag span = " << charged_flag_span << "\n";
    std::cout << "Actual execution span = " << actual_execution_span << "\n";

    return 0;
}
