package store

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

var ctx = context.Background()

func must[T any](v T, err error) func(testing.TB) T {
	return func(t testing.TB) T {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
}

func ok(t testing.TB, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func openAt(t testing.TB, path string) *Store {
	t.Helper()
	s := must(Open(path))(t)
	t.Cleanup(func() { s.Close() })
	return s
}

func newStore(t testing.TB) (*Store, Enrollment) {
	t.Helper()
	dir := t.TempDir()
	s := openAt(t, filepath.Join(dir, "craft.db"))
	return s, enroll(t, s, dir, "one")
}

func enroll(t testing.TB, s *Store, dir, name string) Enrollment {
	t.Helper()
	return must(s.CreateEnrollment(ctx, Enrollment{
		ChallengeSlug: "redis", Language: "go", CatalogSHA: "abc", TesterVersion: "v1",
		RepoPath: filepath.Join(dir, name), BarePath: filepath.Join(dir, name+".git"),
	}))(t)
}

func startRun(t testing.TB, s *Store, enrollment int64, kind Kind, stage string) Run {
	t.Helper()
	r := must(s.CreateRun(ctx, Run{EnrollmentID: enrollment, Kind: kind, CommitSHA: "sha", StageSlug: stage}))(t)
	ok(t, s.SetRunStatus(ctx, r.ID, Building))
	ok(t, s.SetRunStatus(ctx, r.ID, Running))
	return r
}

func completed(t testing.TB, s *Store, id int64) []string {
	t.Helper()
	var got []string
	for slug := range must(s.Completed(ctx, id))(t) {
		got = append(got, slug)
	}
	slices.Sort(got)
	return got
}

func TestOnlyPassedSubmitsRecordCompletion(t *testing.T) {
	s, e := newStore(t)
	for _, kind := range []Kind{KindTest, KindSubmit} {
		for _, st := range []Status{Passed, Failed, CompileFailed, TimedOut, OutOfMemory, InfraError} {
			stage := string(kind) + "-" + string(st)
			r := startRun(t, s, e.ID, kind, stage)
			code := 3
			ok(t, s.FinishRun(ctx, r.ID, st, &code))
			got := must(s.RecentRuns(ctx, e.ID, 1))(t)[0]
			if got.Status != st || got.ExitCode == nil || *got.ExitCode != 3 || got.FinishedAt == nil {
				t.Errorf("%s: stored %+v", stage, got)
			}
		}
	}
	if got := completed(t, s, e.ID); !slices.Equal(got, []string{"submit-passed"}) {
		t.Fatalf("completed %v, want only submit-passed", got)
	}
	// Passing the same stage again, and another enrollment's view.
	r := startRun(t, s, e.ID, KindSubmit, "submit-passed")
	ok(t, s.FinishRun(ctx, r.ID, Passed, nil))
	if got := must(s.RecentRuns(ctx, e.ID, 1))(t)[0]; got.ExitCode != nil {
		t.Errorf("nil exit code read back as %d", *got.ExitCode)
	}
	other := enroll(t, s, t.TempDir(), "other")
	if got := completed(t, s, other.ID); len(got) != 0 {
		t.Errorf("completion leaked into another enrollment: %v", got)
	}
}

func TestDoubleFinishChangesNothing(t *testing.T) {
	s, e := newStore(t)
	r := startRun(t, s, e.ID, KindSubmit, "a")
	one, zero := 1, 0
	ok(t, s.FinishRun(ctx, r.ID, Failed, &one))
	before := must(s.RecentRuns(ctx, e.ID, 9))(t)
	if err := s.FinishRun(ctx, r.ID, Passed, &zero); err == nil {
		t.Fatal("second finish succeeded")
	}
	if err := s.SetRunStatus(ctx, r.ID, Running); err == nil {
		t.Fatal("finished run restarted")
	}
	if after := must(s.RecentRuns(ctx, e.ID, 9))(t); !reflect.DeepEqual(before, after) {
		t.Errorf("run changed from %+v to %+v", before, after)
	}
	if got := completed(t, s, e.ID); len(got) != 0 {
		t.Errorf("completed %v", got)
	}
}

func TestConcurrentFinishHasOneWinner(t *testing.T) {
	s, e := newStore(t)
	r := startRun(t, s, e.ID, KindSubmit, "a")
	var wg sync.WaitGroup
	errs := make([]error, 8)
	for i := range errs {
		wg.Go(func() { errs[i] = s.FinishRun(ctx, r.ID, Passed, nil) })
	}
	wg.Wait()
	wins := 0
	for _, err := range errs {
		if err == nil {
			wins++
		} else if !strings.Contains(err.Error(), "already finished") {
			t.Errorf("unexpected error: %v", err)
		}
	}
	if wins != 1 {
		t.Errorf("%d calls succeeded, want 1", wins)
	}
}

// If recording the completion fails, the run must not look finished either.
func TestFinishRunIsAtomic(t *testing.T) {
	s, e := newStore(t)
	r := startRun(t, s, e.ID, KindSubmit, "a")
	must(s.db.Exec(`CREATE TRIGGER boom BEFORE INSERT ON stage_completions BEGIN SELECT RAISE(ABORT, 'boom'); END`))(t)
	if err := s.FinishRun(ctx, r.ID, Passed, nil); err == nil {
		t.Fatal("want error")
	}
	if got := must(s.RecentRuns(ctx, e.ID, 1))(t)[0]; got.Status != Running || got.FinishedAt != nil {
		t.Errorf("run half finished: %+v", got)
	}
}

func TestTransitions(t *testing.T) {
	s, e := newStore(t)
	all := []Status{Queued, Building, Running, Passed, Failed, CompileFailed, TimedOut, OutOfMemory, InfraError, "bogus", ""}
	allowed := map[Status][]Status{
		Queued:   {Building, InfraError},
		Building: {Running, InfraError},
		Running:  {Passed, Failed, CompileFailed, TimedOut, OutOfMemory, InfraError},
	}
	for from, tos := range allowed {
		for _, to := range all {
			r := must(s.CreateRun(ctx, Run{EnrollmentID: e.ID, Kind: KindTest, StageSlug: "a"}))(t)
			for _, step := range []Status{Building, Running} {
				if from == Queued || (from == Building && step == Running) {
					break
				}
				ok(t, s.SetRunStatus(ctx, r.ID, step))
			}
			setErr, finErr := s.SetRunStatus(ctx, r.ID, to), error(nil)
			if setErr != nil {
				finErr = s.FinishRun(ctx, r.ID, to, nil)
			}
			if to.Terminal() && setErr == nil {
				t.Errorf("SetRunStatus accepted terminal %s", to)
			}
			if got, want := setErr == nil || finErr == nil, slices.Contains(tos, to); got != want {
				t.Errorf("%s -> %q: allowed=%v, want %v (%v, %v)", from, to, got, want, setErr, finErr)
			}
		}
	}
}

func TestMissingAndInvalid(t *testing.T) {
	s, e := newStore(t)
	_, runErr := s.CreateRun(ctx, Run{EnrollmentID: 99, Kind: KindTest})
	_, repoErr := s.EnrollmentByRepo(ctx, "nowhere")
	_, bareErr := s.EnrollmentByBare(ctx, "nowhere")
	_, commitErr := s.RunByCommit(ctx, e.ID, KindTest, "nope")
	for name, err := range map[string]error{
		"SetRunStatus": s.SetRunStatus(ctx, 99, Building), "SetRunLog": s.SetRunLog(ctx, 99, "x"),
		"FinishRun": s.FinishRun(ctx, 99, Passed, nil), "AddExtension": s.AddExtension(ctx, 99, "x"),
		"CreateRun": runErr, "EnrollmentByRepo": repoErr, "EnrollmentByBare": bareErr, "RunByCommit": commitErr,
	} {
		if !errors.Is(err, ErrNotFound) {
			t.Errorf("%s: got %v, want ErrNotFound", name, err)
		}
	}
	if _, err := s.CreateRun(ctx, Run{EnrollmentID: e.ID, Kind: "other", StageSlug: "a"}); err == nil {
		t.Error("invalid kind accepted")
	}
	if _, err := s.CreateRun(ctx, Run{EnrollmentID: e.ID, Kind: KindSubmit}); err == nil {
		t.Error("submit without a stage accepted")
	}
	if _, err := s.CreateEnrollment(ctx, Enrollment{BarePath: "x"}); err == nil {
		t.Error("empty repo path accepted")
	}
	if _, err := Open(""); err == nil {
		t.Error("empty database path accepted")
	}
}

func TestRunQueries(t *testing.T) {
	s, e := newStore(t)
	code, now := 1, time.Now()
	var ids []int64
	for i := range 4 {
		kind := []Kind{KindTest, KindSubmit}[i%2]
		r := must(s.CreateRun(ctx, Run{EnrollmentID: e.ID, Kind: kind, CommitSHA: "c", StageSlug: "a",
			Status: Passed, ExitCode: &code, FinishedAt: &now}))(t)
		if r.Status != Queued || r.ExitCode != nil || r.FinishedAt != nil {
			t.Errorf("new run is not fresh: %+v", r)
		}
		ids = append(ids, r.ID)
	}
	ok(t, s.SetRunLog(ctx, ids[3], `C:\logs\a b.log`))
	got := must(s.RecentRuns(ctx, e.ID, 3))(t)
	if len(got) != 3 || got[0].ID != ids[3] || got[2].ID != ids[1] {
		t.Errorf("RecentRuns: %+v", got)
	}
	if got[0].LogPath != `C:\logs\a b.log` {
		t.Errorf("log path %q", got[0].LogPath)
	}
	if got := must(s.RecentRuns(ctx, e.ID, -1))(t); len(got) != 0 {
		t.Errorf("negative limit returned %d runs", len(got))
	}
	if r := must(s.RunByCommit(ctx, e.ID, KindTest, "c"))(t); r.ID != ids[2] {
		t.Errorf("RunByCommit returned run %d, want %d", r.ID, ids[2])
	}
}

func TestExtensions(t *testing.T) {
	s, e := newStore(t)
	check := func(want ...string) {
		t.Helper()
		if got := must(s.Extensions(ctx, e.ID))(t); !slices.Equal(got, want) {
			t.Errorf("got %v, want %v", got, want)
		}
	}
	check()
	for _, x := range []string{"zeta", "alpha", "mid", "zeta"} {
		ok(t, s.AddExtension(ctx, e.ID, x))
	}
	check("zeta", "alpha", "mid")
	ok(t, s.RemoveExtension(ctx, e.ID, "alpha"))
	ok(t, s.RemoveExtension(ctx, e.ID, "alpha"))
	check("zeta", "mid")
	ok(t, s.AddExtension(ctx, e.ID, "alpha"))
	check("zeta", "mid", "alpha")
}

func TestFailInterrupted(t *testing.T) {
	s, e := newStore(t)
	must(s.CreateRun(ctx, Run{EnrollmentID: e.ID, Kind: KindSubmit, StageSlug: "a"}))(t)
	b := must(s.CreateRun(ctx, Run{EnrollmentID: e.ID, Kind: KindSubmit, StageSlug: "a"}))(t)
	ok(t, s.SetRunStatus(ctx, b.ID, Building))
	startRun(t, s, e.ID, KindSubmit, "a")
	done := startRun(t, s, e.ID, KindSubmit, "b")
	ok(t, s.FinishRun(ctx, done.ID, Passed, nil))

	if n := must(s.FailInterrupted(ctx))(t); n != 3 {
		t.Errorf("failed %d runs, want 3", n)
	}
	for _, r := range must(s.RecentRuns(ctx, e.ID, 9))(t) {
		want := InfraError
		if r.ID == done.ID {
			want = Passed
		}
		if r.Status != want || r.FinishedAt == nil {
			t.Errorf("run %d: %+v, want %s", r.ID, r, want)
		}
	}
	if n := must(s.FailInterrupted(ctx))(t); n != 0 {
		t.Errorf("second call failed %d runs", n)
	}
	if got := completed(t, s, e.ID); !slices.Equal(got, []string{"b"}) {
		t.Errorf("completed %v", got)
	}
}

func TestReopenKeepsEverything(t *testing.T) {
	path := filepath.Join(t.TempDir(), "new", "nested", "craft.db")
	s := openAt(t, path)
	e := enroll(t, s, t.TempDir(), "one")
	if e.CreatedAt.IsZero() || e.CreatedAt.Location() != time.UTC {
		t.Errorf("CreatedAt %v is not a UTC time", e.CreatedAt)
	}
	r := startRun(t, s, e.ID, KindSubmit, "a")
	ok(t, s.FinishRun(ctx, r.ID, Passed, nil))
	ok(t, s.AddExtension(ctx, e.ID, "x"))
	runs := must(s.RecentRuns(ctx, e.ID, 9))(t)
	if !runs[0].StartedAt.Equal(r.StartedAt) || runs[0].StartedAt.Location() != time.UTC || runs[0].FinishedAt.Location() != time.UTC {
		t.Errorf("run times wrong: %+v", runs[0])
	}
	ok(t, s.Close())

	s = openAt(t, path)
	if got := must(s.Enrollments(ctx))(t); !reflect.DeepEqual(got, []Enrollment{e}) {
		t.Errorf("enrollments: got %+v, want %+v", got, e)
	}
	if got := must(s.RecentRuns(ctx, e.ID, 9))(t); !reflect.DeepEqual(got, runs) {
		t.Errorf("runs: got %+v, want %+v", got, runs)
	}
	if got := completed(t, s, e.ID); !slices.Equal(got, []string{"a"}) {
		t.Errorf("completed %v", got)
	}
	if got := must(s.Extensions(ctx, e.ID))(t); !slices.Equal(got, []string{"x"}) {
		t.Errorf("extensions %v", got)
	}
}

func TestPathLookup(t *testing.T) {
	s, e := newStore(t)
	same := []string{e.RepoPath, e.RepoPath + string(filepath.Separator), filepath.Join(e.RepoPath, "sub") + "/.."}
	if runtime.GOOS == "windows" {
		same = append(same, strings.ToUpper(e.RepoPath), strings.ToLower(e.RepoPath), filepath.ToSlash(e.RepoPath))
	}
	for i, p := range same {
		got, err := s.EnrollmentByRepo(ctx, p)
		if err != nil || got.ID != e.ID || got.RepoPath != e.RepoPath {
			t.Errorf("lookup %q: %+v, %v", p, got, err)
		}
		if _, err := s.CreateEnrollment(ctx, Enrollment{RepoPath: p, BarePath: fmt.Sprint("b", i)}); err == nil {
			t.Errorf("duplicate repo %q accepted", p)
		}
	}
	bare := e.BarePath
	if runtime.GOOS == "windows" {
		bare = strings.ToUpper(filepath.ToSlash(bare))
	}
	if got, err := s.EnrollmentByBare(ctx, bare); err != nil || got.ID != e.ID {
		t.Errorf("bare lookup: %+v, %v", got, err)
	}
	if _, err := s.CreateEnrollment(ctx, Enrollment{RepoPath: "other", BarePath: bare}); err == nil {
		t.Error("duplicate bare path accepted")
	}
	t.Chdir(filepath.Dir(e.RepoPath))
	if got, err := s.EnrollmentByRepo(ctx, "one"); err != nil || got.ID != e.ID {
		t.Errorf("relative lookup: %+v, %v", got, err)
	}
}

func TestAwkwardDatabasePaths(t *testing.T) {
	names := []string{"with space", "a#b", "100%", "a%20b", "a%3Fb", "a&b=c;d+e", "日本 é", "a?b"}
	for _, name := range names {
		t.Run(name, func(t *testing.T) {
			// The URI must decode to the same path, on every platform.
			u := must(url.Parse(dsn("/x/" + name + "/craft.db")))(t)
			if u.Path != "/x/"+name+"/craft.db" || u.Fragment != "" || len(u.Query()["_pragma"]) != 2 {
				t.Errorf("DSN %s does not round-trip", u)
			}
			if runtime.GOOS == "windows" && strings.Contains(name, "?") {
				return // not a legal file name
			}
			path := filepath.Join(t.TempDir(), name, name+".db")
			s := openAt(t, path)
			enroll(t, s, t.TempDir(), "one")
			ok(t, s.Close())
			if st, err := os.Stat(path); err != nil || st.Size() == 0 {
				t.Fatalf("database is not at %s: %v", path, err)
			}
			if got := must(openAt(t, path).Enrollments(ctx))(t); len(got) != 1 {
				t.Errorf("%d enrollments after reopening", len(got))
			}
		})
	}
}

func TestEveryConnectionIsConfigured(t *testing.T) {
	s, _ := newStore(t)
	for i := range 4 { // held open together, so each is a separate connection
		c := must(s.db.Conn(ctx))(t)
		defer c.Close()
		for pragma, want := range map[string]string{"foreign_keys": "1", "busy_timeout": "5000", "journal_mode": "wal"} {
			var got string
			ok(t, c.QueryRowContext(ctx, "PRAGMA "+pragma).Scan(&got))
			if got != want {
				t.Errorf("connection %d: %s = %s, want %s", i, pragma, got, want)
			}
		}
	}
}

func TestNewerDatabaseIsRefusedUntouched(t *testing.T) {
	path := filepath.Join(t.TempDir(), "craft.db")
	db := must(sql.Open("sqlite", dsn(path)))(t)
	must(db.Exec(fmt.Sprintf("PRAGMA user_version = %d", len(migrations)+1)))(t)
	ok(t, db.Close())
	before := must(os.ReadFile(path))(t)
	s, err := Open(path)
	if err == nil {
		s.Close()
		t.Fatal("newer database opened")
	}
	if !strings.Contains(err.Error(), "not supported") {
		t.Errorf("unhelpful error: %v", err)
	}
	if !slices.Equal(before, must(os.ReadFile(path))(t)) {
		t.Error("refused database was modified")
	}
}

func TestConcurrentOpensAndWrites(t *testing.T) {
	const stores, writes = 8, 10
	path := filepath.Join(t.TempDir(), "craft.db")
	var wg sync.WaitGroup
	for i := range stores {
		wg.Go(func() {
			if err := openAndWrite(path, fmt.Sprint("s", i), writes); err != nil {
				t.Error(err)
			}
		})
	}
	wg.Wait()
	checkWrites(t, path, stores, writes)
}

// The same with real processes, which is how a hook and a CLI command meet.
func TestConcurrentProcesses(t *testing.T) {
	const procs, writes = 4, 10
	path := filepath.Join(t.TempDir(), "craft.db")
	exe := must(os.Executable())(t)
	var wg sync.WaitGroup
	for i := range procs {
		wg.Go(func() {
			cmd := exec.Command(exe, "-test.run=^TestHelperProcess$")
			cmd.Env = append(os.Environ(), "STORE_TEST_DB="+path, fmt.Sprint("STORE_TEST_NAME=p", i))
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Errorf("process %d: %v\n%s", i, err, out)
			}
		})
	}
	wg.Wait()
	checkWrites(t, path, procs, writes)
}

func TestHelperProcess(t *testing.T) {
	path := os.Getenv("STORE_TEST_DB")
	if path == "" {
		t.Skip("only runs as a child of TestConcurrentProcesses")
	}
	ok(t, openAndWrite(path, os.Getenv("STORE_TEST_NAME"), 10))
}

func openAndWrite(path, name string, writes int) error {
	s, err := Open(path)
	if err != nil {
		return err
	}
	defer s.Close()
	e, err := s.CreateEnrollment(ctx, Enrollment{RepoPath: name, BarePath: name + ".git"})
	if err != nil {
		return err
	}
	for i := range writes {
		r, err := s.CreateRun(ctx, Run{EnrollmentID: e.ID, Kind: KindSubmit, StageSlug: fmt.Sprint(i)})
		if err != nil {
			return err
		}
		if err := errors.Join(s.SetRunStatus(ctx, r.ID, Building), s.SetRunStatus(ctx, r.ID, Running),
			s.FinishRun(ctx, r.ID, Passed, nil)); err != nil {
			return err
		}
	}
	return nil
}

func checkWrites(t *testing.T, path string, writers, writes int) {
	t.Helper()
	s := openAt(t, path)
	all := must(s.Enrollments(ctx))(t)
	if len(all) != writers {
		t.Fatalf("%d enrollments, want %d", len(all), writers)
	}
	for _, e := range all {
		if got := completed(t, s, e.ID); len(got) != writes {
			t.Errorf("enrollment %d: %d completions, want %d", e.ID, len(got), writes)
		}
	}
}
