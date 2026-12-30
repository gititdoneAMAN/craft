// Package store keeps enrollments, runs and progress in SQLite.
package store

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

// ErrNotFound reports that the requested enrollment or run does not exist.
var ErrNotFound = errors.New("not found")

// Status is the state of a run.
type Status string

const (
	Queued        Status = "queued"
	Building      Status = "building"
	Running       Status = "running"
	Passed        Status = "passed"
	Failed        Status = "failed"
	CompileFailed Status = "compile_failed"
	TimedOut      Status = "timed_out"
	OutOfMemory   Status = "out_of_memory"
	InfraError    Status = "infra_error"
)

// Terminal reports whether a run in this status is finished.
func (s Status) Terminal() bool {
	switch s {
	case Passed, Failed, CompileFailed, TimedOut, OutOfMemory, InfraError:
		return true
	}
	return false
}

// canBecome is the run state machine: queued -> building -> running -> any
// terminal status, and infra_error from every unfinished status.
func (s Status) canBecome(next Status) bool {
	switch s {
	case Queued:
		return next == Building || next == InfraError
	case Building:
		return next == Running || next == InfraError
	case Running:
		return next.Terminal()
	}
	return false
}

// Kind says what started a run.
type Kind string

const (
	KindTest   Kind = "test"   // craft test: never advances progress
	KindSubmit Kind = "submit" // git push: advances progress when it passes
)

// Enrollment is one challenge being solved in one language, pinned to a
// catalog commit and tester version.
type Enrollment struct {
	ID                                                                     int64
	ChallengeSlug, Language, CatalogSHA, TesterVersion, RepoPath, BarePath string
	CreatedAt                                                              time.Time
}

// Run is one execution of the tester.
type Run struct {
	ID, EnrollmentID     int64
	Kind                 Kind
	CommitSHA, StageSlug string
	Status               Status
	ExitCode             *int
	StartedAt            time.Time
	FinishedAt           *time.Time
	LogPath              string
}

const (
	enrollmentCols = `id, challenge_slug, language, catalog_sha, tester_version, repo_path, bare_path, created_at`
	runCols        = `id, enrollment_id, kind, commit_sha, stage_slug, status, exit_code, started_at, finished_at, log_path`
)

// CreateEnrollment stores e and returns it with its ID. A zero CreatedAt means
// now. It fails if the repo or bare path already belongs to an enrollment.
func (s *Store) CreateEnrollment(ctx context.Context, e Enrollment) (Enrollment, error) {
	repoKey, err := pathKey(e.RepoPath)
	if err != nil {
		return Enrollment{}, fmt.Errorf("create enrollment: repo path: %w", err)
	}
	bareKey, err := pathKey(e.BarePath)
	if err != nil {
		return Enrollment{}, fmt.Errorf("create enrollment: bare path: %w", err)
	}
	e.CreatedAt = orNow(e.CreatedAt)
	err = s.db.QueryRowContext(ctx, `INSERT INTO enrollments
		(challenge_slug, language, catalog_sha, tester_version, repo_path, repo_key, bare_path, bare_key, created_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING id`,
		e.ChallengeSlug, e.Language, e.CatalogSHA, e.TesterVersion,
		e.RepoPath, repoKey, e.BarePath, bareKey, e.CreatedAt.UnixNano()).Scan(&e.ID)
	if err != nil {
		return Enrollment{}, fmt.Errorf("create enrollment: %w", err)
	}
	return e, nil
}

// Enrollments returns every enrollment, oldest first.
func (s *Store) Enrollments(ctx context.Context) ([]Enrollment, error) {
	return queryAll(ctx, s.db, "list enrollments", scanEnrollment,
		`SELECT `+enrollmentCols+` FROM enrollments ORDER BY id`)
}

// EnrollmentByRepo finds the enrollment whose working repository is repoPath.
func (s *Store) EnrollmentByRepo(ctx context.Context, repoPath string) (Enrollment, error) {
	return s.enrollmentByPath(ctx, "repo_key", repoPath)
}

// EnrollmentByBare finds the enrollment whose bare repository is barePath.
func (s *Store) EnrollmentByBare(ctx context.Context, barePath string) (Enrollment, error) {
	return s.enrollmentByPath(ctx, "bare_key", barePath)
}

func (s *Store) enrollmentByPath(ctx context.Context, column, path string) (Enrollment, error) {
	key, err := pathKey(path)
	if err != nil {
		return Enrollment{}, fmt.Errorf("find enrollment: %w", err)
	}
	e, err := scanEnrollment(s.db.QueryRowContext(ctx,
		`SELECT `+enrollmentCols+` FROM enrollments WHERE `+column+` = ?`, key))
	if err != nil {
		return Enrollment{}, fmt.Errorf("find enrollment for %s: %w", path, notFound(err))
	}
	return e, nil
}

// Completed returns the slugs of the stages the enrollment has completed.
func (s *Store) Completed(ctx context.Context, enrollmentID int64) (map[string]bool, error) {
	slugs, err := queryAll(ctx, s.db, "list completed stages", scanString,
		`SELECT stage_slug FROM stage_completions WHERE enrollment_id = ?`, enrollmentID)
	if err != nil {
		return nil, err
	}
	done := make(map[string]bool, len(slugs))
	for _, slug := range slugs {
		done[slug] = true
	}
	return done, nil
}

// Extensions returns the enabled extensions in the order they were added.
func (s *Store) Extensions(ctx context.Context, enrollmentID int64) ([]string, error) {
	return queryAll(ctx, s.db, "list extensions", scanString,
		`SELECT extension_slug FROM enabled_extensions WHERE enrollment_id = ? ORDER BY position`, enrollmentID)
}

// AddExtension enables an extension after those already enabled. Adding one
// that is already enabled changes nothing.
func (s *Store) AddExtension(ctx context.Context, enrollmentID int64, slug string) error {
	if slug == "" {
		return errors.New("add extension: empty slug")
	}
	_, err := s.db.ExecContext(ctx, `INSERT INTO enabled_extensions (enrollment_id, extension_slug, position)
		SELECT ?1, ?2, COALESCE(MAX(position), 0) + 1 FROM enabled_extensions WHERE enrollment_id = ?1
		ON CONFLICT (enrollment_id, extension_slug) DO NOTHING`, enrollmentID, slug)
	if isForeignKey(err) {
		err = fmt.Errorf("enrollment %d: %w", enrollmentID, ErrNotFound)
	}
	if err != nil {
		return fmt.Errorf("add extension %s: %w", slug, err)
	}
	return nil
}

// RemoveExtension disables an extension. Completed stages are kept. Removing
// one that is not enabled changes nothing.
func (s *Store) RemoveExtension(ctx context.Context, enrollmentID int64, slug string) error {
	_, err := s.db.ExecContext(ctx,
		`DELETE FROM enabled_extensions WHERE enrollment_id = ? AND extension_slug = ?`, enrollmentID, slug)
	if err != nil {
		return fmt.Errorf("remove extension %s: %w", slug, err)
	}
	return nil
}

// CreateRun stores a new run and returns it with its ID. It always starts as
// Queued and unfinished, whatever r says. A zero StartedAt means now.
func (s *Store) CreateRun(ctx context.Context, r Run) (Run, error) {
	if r.Kind != KindTest && r.Kind != KindSubmit {
		return Run{}, fmt.Errorf("create run: invalid kind %q", r.Kind)
	}
	if r.Kind == KindSubmit && r.StageSlug == "" {
		return Run{}, errors.New("create run: a submit run needs a stage")
	}
	r.Status, r.ExitCode, r.FinishedAt = Queued, nil, nil
	r.StartedAt = orNow(r.StartedAt)
	err := s.db.QueryRowContext(ctx, `INSERT INTO runs
		(enrollment_id, kind, commit_sha, stage_slug, status, started_at, log_path)
		VALUES (?, ?, ?, ?, ?, ?, ?) RETURNING id`,
		r.EnrollmentID, r.Kind, r.CommitSHA, r.StageSlug, r.Status, r.StartedAt.UnixNano(), r.LogPath).Scan(&r.ID)
	if isForeignKey(err) {
		err = fmt.Errorf("enrollment %d: %w", r.EnrollmentID, ErrNotFound)
	}
	if err != nil {
		return Run{}, fmt.Errorf("create run: %w", err)
	}
	return r, nil
}

// SetRunStatus moves an unfinished run to its next unfinished status. Use
// FinishRun for terminal statuses.
func (s *Store) SetRunStatus(ctx context.Context, runID int64, next Status) error {
	if next.Terminal() {
		return fmt.Errorf("run %d: %s is a final status: use FinishRun", runID, next)
	}
	return s.transition(ctx, runID, next, func(tx *sql.Tx, _ Run) error {
		_, err := tx.ExecContext(ctx, `UPDATE runs SET status = ? WHERE id = ?`, next, runID)
		return err
	})
}

// SetRunLog records where the run's log is. It is allowed at any time.
func (s *Store) SetRunLog(ctx context.Context, runID int64, logPath string) error {
	res, err := s.db.ExecContext(ctx, `UPDATE runs SET log_path = ? WHERE id = ?`, logPath, runID)
	if err != nil {
		return fmt.Errorf("run %d: set log: %w", runID, err)
	}
	if n, err := res.RowsAffected(); err != nil {
		return fmt.Errorf("run %d: set log: %w", runID, err)
	} else if n == 0 {
		return fmt.Errorf("run %d: %w", runID, ErrNotFound)
	}
	return nil
}

// FinishRun stores the run's final status, exit code and finish time and, when
// a submit run passed, marks its stage complete, all in one transaction.
// Finishing a finished run is an error and changes nothing. A run that never
// reached Running can only finish as InfraError.
func (s *Store) FinishRun(ctx context.Context, runID int64, final Status, exitCode *int) error {
	if !final.Terminal() {
		return fmt.Errorf("run %d: %q is not a final status", runID, final)
	}
	return s.transition(ctx, runID, final, func(tx *sql.Tx, r Run) error {
		now := time.Now().UnixNano()
		if _, err := tx.ExecContext(ctx, `UPDATE runs SET status = ?, exit_code = ?, finished_at = ? WHERE id = ?`,
			final, exitCode, now, runID); err != nil {
			return err
		}
		if r.Kind != KindSubmit || final != Passed {
			return nil
		}
		// Passing a stage again keeps the first completion.
		_, err := tx.ExecContext(ctx, `INSERT INTO stage_completions (enrollment_id, stage_slug, run_id, completed_at)
			VALUES (?, ?, ?, ?) ON CONFLICT (enrollment_id, stage_slug) DO NOTHING`,
			r.EnrollmentID, r.StageSlug, runID, now)
		return err
	})
}

// transition applies a status change in a transaction after checking that the
// state machine allows it.
func (s *Store) transition(ctx context.Context, runID int64, next Status, apply func(*sql.Tx, Run) error) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("run %d: %w", runID, err)
	}
	defer tx.Rollback()
	r, err := scanRun(tx.QueryRowContext(ctx, `SELECT `+runCols+` FROM runs WHERE id = ?`, runID))
	if err != nil {
		return fmt.Errorf("run %d: %w", runID, notFound(err))
	}
	if r.Status.Terminal() {
		return fmt.Errorf("run %d: already finished as %s", runID, r.Status)
	}
	if !r.Status.canBecome(next) {
		return fmt.Errorf("run %d: cannot go from %s to %q", runID, r.Status, next)
	}
	if err := apply(tx, r); err != nil {
		return fmt.Errorf("run %d: set status %s: %w", runID, next, err)
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("run %d: set status %s: %w", runID, next, err)
	}
	return nil
}

// RecentRuns returns up to limit runs, newest first.
func (s *Store) RecentRuns(ctx context.Context, enrollmentID int64, limit int) ([]Run, error) {
	return queryAll(ctx, s.db, "list runs", scanRun,
		`SELECT `+runCols+` FROM runs WHERE enrollment_id = ? ORDER BY id DESC LIMIT ?`,
		enrollmentID, max(limit, 0)) // SQLite reads a negative limit as no limit
}

// RunByCommit returns the newest run of the given kind for a commit.
func (s *Store) RunByCommit(ctx context.Context, enrollmentID int64, kind Kind, sha string) (Run, error) {
	r, err := scanRun(s.db.QueryRowContext(ctx, `SELECT `+runCols+` FROM runs
		WHERE enrollment_id = ? AND kind = ? AND commit_sha = ? ORDER BY id DESC LIMIT 1`, enrollmentID, kind, sha))
	if err != nil {
		return Run{}, fmt.Errorf("find %s run for commit %s: %w", kind, sha, notFound(err))
	}
	return r, nil
}

// FailInterrupted marks every unfinished run as InfraError and returns how many
// there were. Call it only while holding the lock that runs are made under, or
// it will also fail a run that is still in progress elsewhere.
func (s *Store) FailInterrupted(ctx context.Context) (int, error) {
	res, err := s.db.ExecContext(ctx, `UPDATE runs SET status = ?, finished_at = ? WHERE status IN (?, ?, ?)`,
		InfraError, time.Now().UnixNano(), Queued, Building, Running)
	if err != nil {
		return 0, fmt.Errorf("fail interrupted runs: %w", err)
	}
	n, err := res.RowsAffected()
	if err != nil {
		return 0, fmt.Errorf("fail interrupted runs: %w", err)
	}
	return int(n), nil
}

// pathKey is the form in which paths are compared: absolute, clean and, on
// Windows, with one kind of slash and one case.
func pathKey(path string) (string, error) {
	if path == "" {
		return "", errors.New("empty path")
	}
	abs, err := filepath.Abs(path) // also cleans
	if err != nil {
		return "", err
	}
	if runtime.GOOS == "windows" {
		abs = strings.ToLower(abs)
	}
	return abs, nil
}

type scanner interface{ Scan(dest ...any) error }

func scanEnrollment(row scanner) (e Enrollment, err error) {
	var created int64
	err = row.Scan(&e.ID, &e.ChallengeSlug, &e.Language, &e.CatalogSHA, &e.TesterVersion, &e.RepoPath, &e.BarePath, &created)
	e.CreatedAt = fromNano(created)
	return e, err
}

func scanRun(row scanner) (r Run, err error) {
	var started int64
	var finished *int64
	err = row.Scan(&r.ID, &r.EnrollmentID, &r.Kind, &r.CommitSHA, &r.StageSlug, &r.Status, &r.ExitCode, &started, &finished, &r.LogPath)
	r.StartedAt = fromNano(started)
	if finished != nil {
		t := fromNano(*finished)
		r.FinishedAt = &t
	}
	return r, err
}

func scanString(row scanner) (v string, err error) {
	err = row.Scan(&v)
	return v, err
}

func queryAll[T any](ctx context.Context, db *sql.DB, what string, scan func(scanner) (T, error), query string, args ...any) ([]T, error) {
	rows, err := db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", what, err)
	}
	defer rows.Close()
	var all []T
	for rows.Next() {
		v, err := scan(rows)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", what, err)
		}
		all = append(all, v)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("%s: %w", what, err)
	}
	return all, nil
}

func notFound(err error) error {
	if errors.Is(err, sql.ErrNoRows) {
		return ErrNotFound
	}
	return err
}

func fromNano(n int64) time.Time { return time.Unix(0, n).UTC() }

// orNow returns t, or the current time if t is zero, exactly as it will read
// back from the database.
func orNow(t time.Time) time.Time {
	if t.IsZero() {
		t = time.Now()
	}
	return fromNano(t.UnixNano())
}
