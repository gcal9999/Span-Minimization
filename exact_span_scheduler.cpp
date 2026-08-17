/*
  Exact offline span minimization with unlimited capacity.

  This implements the dynamic program behind Theorem 3.2 of

      Khandekar, Schieber, Shachnai, and Tamir,
      "Real-time scheduling to minimize machine busy times".

  The candidate-start set is corrected as follows.  When job J is the
  longest job in a subproblem, Lemma 3.3 only requires us to try

      r(J), and d(K) - p(K) for every input job K,

  provided r(J) <= t <= d(J) - p(J).  The upper endpoint is included.
  With these candidates, both t and t + p(J) are interesting times, so
  every recursive state is part of the intended dynamic-programming table.

  Compile on Ubuntu:

      g++ -std=c++17 -O2 -Wall -Wextra -pedantic \
          exact_span_scheduler.cpp -o exact_span_scheduler

  Run:

      ./exact_span_scheduler input.txt output.txt

  Input format (the same as span_scheduler.cpp):

      n
      r_1  p_1  d_1
      r_2  p_2  d_2
      ...
      r_n  p_n  d_n

  Times may be integers or decimal numbers.  Every job must satisfy

      p_j > 0  and  r_j + p_j <= d_j.

  The JOB_SCHEDULE section uses the same columns as the online program.
  Since this exact algorithm has no flag intervals, flag_index is -1 and
  is_flag_job is 0 for every job.

  Important: this is the polynomial-time dynamic program from the paper,
  not a fast algorithm.  Its number of states and transitions can be very
  large, so it is intended for small instances.  It is not suitable for the
  previously generated n = 10000 test instance.

  Created by ChatGPT pro with prodding from Gruia Calinescu August 2026
*/

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

struct Job {
    int id;
    long double release;
    long double processing;
    long double deadline;
    long double starting_deadline;
    int length_index;

    bool scheduled;
    long double execution_start;
    long double execution_end;
};

struct Segment {
    long double start;
    long double end;
};

struct StateKey {
    long double left;
    long double right;
    int length_index;

    bool operator<(const StateKey& other) const {
        if (left != other.left) {
            return left < other.left;
        }
        if (right != other.right) {
            return right < other.right;
        }
        return length_index < other.length_index;
    }
};

struct StateResult {
    long double cost;
    int anchor_job;          // 0-based; -1 means that the state is empty.
    long double anchor_start;
};

static long double comparisonTolerance(long double a, long double b) {
    const long double scale =
        std::max(1.0L, std::max(std::fabs(a), std::fabs(b)));
    return 1.0e-15L * scale;
}

static bool almostEqual(long double a, long double b) {
    return std::fabs(a - b) <= comparisonTolerance(a, b);
}

static bool definitelyLess(long double a, long double b) {
    return a < b - comparisonTolerance(a, b);
}

static bool definitelyGreater(long double a, long double b) {
    return a > b + comparisonTolerance(a, b);
}

class ExactSpanScheduler {
public:
    explicit ExactSpanScheduler(std::vector<Job>& input_jobs)
        : jobs(input_jobs) {
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            starting_deadlines.push_back(jobs[i].starting_deadline);
            distinct_lengths.push_back(jobs[i].processing);
        }

        sortAndRemoveDuplicates(starting_deadlines);
        sortAndRemoveDuplicates(distinct_lengths);

        for (std::size_t i = 0; i < jobs.size(); ++i) {
            jobs[i].length_index = static_cast<int>(
                std::lower_bound(distinct_lengths.begin(),
                                 distinct_lengths.end(),
                                 jobs[i].processing) -
                distinct_lengths.begin());
        }
    }

    long double findOptimalSchedule() {
        if (jobs.empty()) {
            return 0.0L;
        }

        long double left = jobs[0].release;
        long double right = jobs[0].deadline;
        int maximum_length_index = jobs[0].length_index;

        for (std::size_t i = 1; i < jobs.size(); ++i) {
            left = std::min(left, jobs[i].release);
            right = std::max(right, jobs[i].deadline);
            maximum_length_index =
                std::max(maximum_length_index, jobs[i].length_index);
        }

        const long double optimum =
            solve(left, right, maximum_length_index);
        reconstruct(left, right, maximum_length_index);
        placeJobsCoveredByAnchors();
        return optimum;
    }

    std::size_t numberOfStates() const {
        return memo.size();
    }

private:
    std::vector<Job>& jobs;
    std::vector<long double> starting_deadlines;
    std::vector<long double> distinct_lengths;
    std::map<StateKey, StateResult> memo;

    static void sortAndRemoveDuplicates(std::vector<long double>& values) {
        std::sort(values.begin(), values.end());
        values.erase(std::unique(values.begin(), values.end()), values.end());
    }

    bool belongsToState(const Job& job,
                        long double left,
                        long double right,
                        long double length_limit) const {
        return !definitelyGreater(job.processing, length_limit) &&
               definitelyLess(left - job.release, job.processing) &&
               definitelyLess(job.deadline - right, job.processing);
    }

    long double solve(long double left,
                      long double right,
                      int length_index) {
        if (right <= left) {
            return 0.0L;
        }

        const StateKey key{left, right, length_index};
        const std::map<StateKey, StateResult>::const_iterator old =
            memo.find(key);
        if (old != memo.end()) {
            return old->second.cost;
        }

        const long double length_limit = distinct_lengths[length_index];

        // Pick a longest job in jobs(left, right, length_limit).  Input order
        // is used as a deterministic tie breaker.
        int anchor = -1;
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            if (!belongsToState(jobs[i], left, right, length_limit)) {
                continue;
            }
            if (anchor < 0 ||
                jobs[i].processing > jobs[anchor].processing) {
                anchor = static_cast<int>(i);
            }
        }

        if (anchor < 0) {
            memo[key] = StateResult{0.0L, -1, 0.0L};
            return 0.0L;
        }

        const Job& job = jobs[anchor];
        const long double infinity =
            std::numeric_limits<long double>::infinity();
        long double best_cost = infinity;
        long double best_start = 0.0L;

        // Evaluate one corrected candidate start.  The inclusive feasibility
        // test is essential when a job has no slack.
        const auto tryStart = [&](long double start,
                                  long double& current_best,
                                  long double& current_start) {
            if (definitelyLess(start, job.release) ||
                definitelyGreater(start, job.starting_deadline)) {
                return;
            }

            const long double finish = start + job.processing;
            const long double overlap_left = std::max(left, start);
            const long double overlap_right = std::min(right, finish);
            const long double overlap =
                std::max(0.0L, overlap_right - overlap_left);

            const long double candidate =
                overlap +
                solve(left, start, job.length_index) +
                solve(finish, right, job.length_index);

            if (!std::isfinite(current_best) ||
                definitelyLess(candidate, current_best) ||
                (almostEqual(candidate, current_best) &&
                 start < current_start)) {
                current_best = candidate;
                current_start = start;
            }
        };

        // Lemma 3.3: J starts either at its own release time or at the start
        // d(K)-p(K) of a busy component.  Do not use all interesting times as
        // candidate starts; that is the state-closure bug in the paper.
        tryStart(job.release, best_cost, best_start);
        for (std::size_t i = 0; i < starting_deadlines.size(); ++i) {
            if (starting_deadlines[i] != job.release) {
                tryStart(starting_deadlines[i], best_cost, best_start);
            }
        }

        if (!std::isfinite(best_cost)) {
            std::cerr << "Internal error: no feasible candidate start for job "
                      << job.id << ".\n";
            std::exit(1);
        }

        memo[key] = StateResult{best_cost, anchor, best_start};
        return best_cost;
    }

    void reconstruct(long double left,
                     long double right,
                     int length_index) {
        if (right <= left) {
            return;
        }

        const StateKey key{left, right, length_index};
        const std::map<StateKey, StateResult>::const_iterator found =
            memo.find(key);
        if (found == memo.end()) {
            std::cerr << "Internal error: missing state during reconstruction.\n";
            std::exit(1);
        }

        const StateResult decision = found->second;
        if (decision.anchor_job < 0) {
            return;
        }

        Job& anchor = jobs[decision.anchor_job];
        const long double start = decision.anchor_start;
        const long double finish = start + anchor.processing;

        reconstruct(left, start, anchor.length_index);
        reconstruct(finish, right, anchor.length_index);

        if (anchor.scheduled) {
            std::cerr << "Internal error: anchor job " << anchor.id
                      << " was reconstructed twice.\n";
            std::exit(1);
        }
        anchor.scheduled = true;
        anchor.execution_start = start;
        anchor.execution_end = finish;
    }

    void placeJobsCoveredByAnchors() {
        std::vector<Segment> anchors;
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            if (jobs[i].scheduled) {
                anchors.push_back(
                    Segment{jobs[i].execution_start,
                            jobs[i].execution_end});
            }
        }

        if (anchors.empty() && !jobs.empty()) {
            std::cerr << "Internal error: reconstruction produced no "
                      << "anchor intervals.\n";
            std::exit(1);
        }

        std::sort(anchors.begin(), anchors.end(),
                  [](const Segment& a, const Segment& b) {
                      if (a.start != b.start) {
                          return a.start < b.start;
                      }
                      return a.end < b.end;
                  });

        std::vector<Segment> paid_components;
        for (std::size_t i = 0; i < anchors.size(); ++i) {
            if (paid_components.empty() ||
                anchors[i].start > paid_components.back().end) {
                paid_components.push_back(anchors[i]);
            } else {
                paid_components.back().end =
                    std::max(paid_components.back().end, anchors[i].end);
            }
        }

        // A job omitted from the recursive children need not fit inside one
        // anchor by itself: it may cross a subproblem boundary into an
        // overlapping ancestor anchor.  It does, however, fit in one connected
        // component of the union of all reconstructed anchor intervals.
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            Job& job = jobs[i];
            if (job.scheduled) {
                continue;
            }

            bool placed = false;
            for (std::size_t k = 0; k < paid_components.size(); ++k) {
                const long double candidate =
                    std::max(job.release, paid_components[k].start);
                if (!definitelyGreater(candidate,
                                       job.starting_deadline) &&
                    !definitelyGreater(candidate + job.processing,
                                       paid_components[k].end)) {
                    job.scheduled = true;
                    job.execution_start = candidate;
                    job.execution_end = candidate + job.processing;
                    placed = true;
                    break;
                }
            }

            if (!placed) {
                std::cerr << "Internal error: job " << job.id
                          << " is not covered by the reconstructed optimal "
                          << "span.\n";
                std::exit(1);
            }
        }
    }
};

static long double unionLength(std::vector<Segment> segments) {
    if (segments.empty()) {
        return 0.0L;
    }

    std::sort(segments.begin(), segments.end(),
              [](const Segment& a, const Segment& b) {
                  if (a.start != b.start) {
                      return a.start < b.start;
                  }
                  return a.end < b.end;
              });

    long double total = 0.0L;
    long double current_start = segments[0].start;
    long double current_end = segments[0].end;

    for (std::size_t i = 1; i < segments.size(); ++i) {
        if (!definitelyGreater(segments[i].start, current_end)) {
            current_end = std::max(current_end, segments[i].end);
        } else {
            total += current_end - current_start;
            current_start = segments[i].start;
            current_end = segments[i].end;
        }
    }

    return total + current_end - current_start;
}

int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0]
                  << " input.txt output.txt\n";
        return 1;
    }

    const std::string input_name = argv[1];
    const std::string output_name = argv[2];

    std::ifstream input(input_name.c_str());
    if (!input) {
        std::cerr << "Error: cannot open input file: " << input_name << "\n";
        return 1;
    }

    long long number_of_jobs_long = 0;
    if (!(input >> number_of_jobs_long) ||
        number_of_jobs_long < 0 ||
        number_of_jobs_long >
            static_cast<long long>(std::numeric_limits<int>::max())) {
        std::cerr << "Error: invalid number of jobs.\n";
        return 1;
    }

    const int number_of_jobs = static_cast<int>(number_of_jobs_long);
    std::vector<Job> jobs(number_of_jobs);

    for (int i = 0; i < number_of_jobs; ++i) {
        long double release = 0.0L;
        long double processing = 0.0L;
        long double deadline = 0.0L;

        if (!(input >> release >> processing >> deadline)) {
            std::cerr << "Error: could not read job " << (i + 1) << ".\n";
            return 1;
        }

        if (!std::isfinite(release) ||
            !std::isfinite(processing) ||
            !std::isfinite(deadline)) {
            std::cerr << "Error: job " << (i + 1)
                      << " contains a non-finite value.\n";
            return 1;
        }
        if (processing <= 0.0L) {
            std::cerr << "Error: job " << (i + 1)
                      << " must have positive processing time.\n";
            return 1;
        }
        if (definitelyGreater(release + processing, deadline)) {
            std::cerr << "Error: job " << (i + 1)
                      << " is infeasible because release + processing > "
                      << "deadline.\n";
            return 1;
        }

        jobs[i] = Job{i + 1,
                      release,
                      processing,
                      deadline,
                      deadline - processing,
                      -1,
                      false,
                      0.0L,
                      0.0L};
    }

    std::string extra_text;
    if (input >> extra_text) {
        std::cerr << "Error: extra data appears after the last job.\n";
        return 1;
    }

    if (number_of_jobs > 100) {
        std::cerr << "Warning: the exact dynamic program is intended for "
                  << "small instances; n = " << number_of_jobs
                  << " may require excessive time and memory.\n";
    }

    ExactSpanScheduler scheduler(jobs);
    const long double optimal_span = scheduler.findOptimalSchedule();

    std::vector<Segment> execution_segments;
    execution_segments.reserve(jobs.size());
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        const Job& job = jobs[i];
        if (!job.scheduled) {
            std::cerr << "Internal error: job " << job.id
                      << " was not scheduled.\n";
            return 1;
        }
        if (definitelyLess(job.execution_start, job.release) ||
            definitelyGreater(job.execution_end, job.deadline) ||
            !almostEqual(job.execution_end - job.execution_start,
                         job.processing)) {
            std::cerr << "Internal error: invalid placement for job "
                      << job.id << ".\n";
            return 1;
        }
        execution_segments.push_back(
            Segment{job.execution_start, job.execution_end});
    }

    const long double actual_span = unionLength(execution_segments);
    if (!almostEqual(actual_span, optimal_span)) {
        std::cerr << "Internal error: reconstructed span "
                  << std::setprecision(20) << actual_span
                  << " differs from DP value " << optimal_span << ".\n";
        return 1;
    }

    std::ofstream output(output_name.c_str());
    if (!output) {
        std::cerr << "Error: cannot open output file: "
                  << output_name << "\n";
        return 1;
    }

    output << std::setprecision(20);
    output << "EXACT OFFLINE SPAN-MINIMIZATION SCHEDULE\n";
    output << "number_of_jobs " << number_of_jobs << "\n";
    output << "number_of_dp_states " << scheduler.numberOfStates() << "\n";
    output << "number_of_flag_intervals 0\n";
    output << "charged_flag_span 0\n";
    output << "optimal_span " << optimal_span << "\n";
    output << "actual_execution_span " << actual_span << "\n\n";

    output << "FLAG_INTERVALS\n";
    output << "flag_index flag_job_id start end length\n\n";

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
               << job.execution_end << " -1 0\n";
    }

    if (!output) {
        std::cerr << "Error while writing output file: "
                  << output_name << "\n";
        return 1;
    }

    std::cout << "Schedule written to " << output_name << "\n";
    std::cout << "DP states = " << scheduler.numberOfStates() << "\n";
    std::cout << "Optimal span = " << std::setprecision(20)
              << optimal_span << "\n";
    std::cout << "Actual execution span = " << actual_span << "\n";

    return 0;
}
