package store

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"

	"modernc.org/sqlite"
	sqlite3 "modernc.org/sqlite/lib"
)

// migrations[i] takes the schema from version i to i+1. Never edit an entry
// that has shipped: append a new one.
var migrations = []string{
	`
CREATE TABLE enrollments (
	id             INTEGER PRIMARY KEY AUTOINCREMENT,
	challenge_slug TEXT    NOT NULL,
	language       TEXT    NOT NULL,
	catalog_sha    TEXT    NOT NULL,
	tester_version TEXT    NOT NULL,
	repo_path      TEXT    NOT NULL,
	repo_key       TEXT    NOT NULL UNIQUE,
	bare_path      TEXT    NOT NULL,
	bare_key       TEXT    NOT NULL UNIQUE,
	created_at     INTEGER NOT NULL -- unix nanoseconds, like every time here
);
CREATE TABLE runs (
	id            INTEGER PRIMARY KEY AUTOINCREMENT,
	enrollment_id INTEGER NOT NULL REFERENCES enrollments(id) ON DELETE CASCADE,
	kind          TEXT    NOT NULL CHECK (kind IN ('test', 'submit')),
	commit_sha    TEXT    NOT NULL,
	stage_slug    TEXT    NOT NULL,
	status        TEXT    NOT NULL,
	exit_code     INTEGER,
	started_at    INTEGER NOT NULL,
	finished_at   INTEGER,
	log_path      TEXT    NOT NULL
);
CREATE INDEX runs_by_enrollment ON runs (enrollment_id, id);
CREATE INDEX runs_by_commit ON runs (enrollment_id, kind, commit_sha, id);
CREATE TABLE stage_completions (
	enrollment_id INTEGER NOT NULL REFERENCES enrollments(id) ON DELETE CASCADE,
	stage_slug    TEXT    NOT NULL,
	run_id        INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
	completed_at  INTEGER NOT NULL,
	PRIMARY KEY (enrollment_id, stage_slug)
) WITHOUT ROWID;
CREATE TABLE enabled_extensions (
	enrollment_id  INTEGER NOT NULL REFERENCES enrollments(id) ON DELETE CASCADE,
	extension_slug TEXT    NOT NULL,
	position       INTEGER NOT NULL,
	PRIMARY KEY (enrollment_id, extension_slug)
) WITHOUT ROWID;
`,
}

const (
	busyTimeout = 5 * time.Second
	openTimeout = 15 * time.Second
)

// Store is the craft database. It is safe for concurrent use, including by
// several processes.
type Store struct{ db *sql.DB }

// Open opens the database at path, creating it and its parent directory if
// needed, and brings its schema up to date. It refuses a database written by a
// newer version of craft.
func Open(path string) (*Store, error) {
	if path == "" {
		return nil, errors.New("store: empty database path")
	}
	abs, err := filepath.Abs(path)
	if err != nil {
		return nil, fmt.Errorf("store: %w", err)
	}
	if err := os.MkdirAll(filepath.Dir(abs), 0o755); err != nil {
		return nil, fmt.Errorf("store: create database directory: %w", err)
	}
	db, err := sql.Open("sqlite", dsn(abs))
	if err != nil {
		return nil, fmt.Errorf("store: open %s: %w", abs, err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), openTimeout)
	defer cancel()
	if err := prepare(ctx, db); err != nil {
		db.Close()
		return nil, fmt.Errorf("store: open %s: %w", abs, err)
	}
	return &Store{db: db}, nil
}

// Close closes the database.
func (s *Store) Close() error { return s.db.Close() }

// dsn builds a file: URI, which is the only form in which a path containing
// '?', '#' or '%' survives. The settings apply to every pooled connection.
// Transactions take the write lock up front, so that they wait for each other
// instead of failing when a read turns into a write.
func dsn(abs string) string {
	p := filepath.ToSlash(abs)
	if !strings.HasPrefix(p, "/") {
		p = "/" + p // C:/x becomes file:///C:/x
	}
	q := url.Values{
		"_pragma": {
			fmt.Sprintf("busy_timeout(%d)", busyTimeout.Milliseconds()),
			"foreign_keys(1)",
		},
		"_txlock": {"immediate"},
	}
	u := url.URL{Scheme: "file", Path: p, RawQuery: q.Encode()}
	return u.String()
}

// prepare switches the database to WAL and migrates it. SQLite can report a
// lock without honouring busy_timeout while the journal mode changes, so this
// retries when another process is opening the same new database.
func prepare(ctx context.Context, db *sql.DB) error {
	for {
		err := prepareOnce(ctx, db)
		if !isBusy(err) {
			return err
		}
		select {
		case <-ctx.Done():
			return err
		case <-time.After(20 * time.Millisecond):
		}
	}
}

func prepareOnce(ctx context.Context, db *sql.DB) error {
	// Checked first so that a newer database is left completely untouched.
	if _, err := schemaVersion(ctx, db); err != nil {
		return err
	}
	// WAL is a persistent property of the file, not of a connection.
	var mode string
	if err := db.QueryRowContext(ctx, "PRAGMA journal_mode = WAL").Scan(&mode); err != nil {
		return fmt.Errorf("enable WAL: %w", err)
	}
	if mode != "wal" {
		return fmt.Errorf("enable WAL: journal mode is %q", mode)
	}

	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("migrate: %w", err)
	}
	defer tx.Rollback()
	// Read again under the write lock: another process may have migrated.
	v, err := schemaVersion(ctx, tx)
	if err != nil {
		return err
	}
	if v == len(migrations) {
		return nil
	}
	for ; v < len(migrations); v++ {
		if _, err := tx.ExecContext(ctx, migrations[v]); err != nil {
			return fmt.Errorf("migrate to version %d: %w", v+1, err)
		}
	}
	if _, err := tx.ExecContext(ctx, fmt.Sprintf("PRAGMA user_version = %d", v)); err != nil {
		return fmt.Errorf("migrate: %w", err)
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("migrate: %w", err)
	}
	return nil
}

type queryer interface {
	QueryRowContext(ctx context.Context, query string, args ...any) *sql.Row
}

func schemaVersion(ctx context.Context, q queryer) (int, error) {
	var v int
	if err := q.QueryRowContext(ctx, "PRAGMA user_version").Scan(&v); err != nil {
		return 0, fmt.Errorf("read schema version: %w", err)
	}
	if v < 0 || v > len(migrations) {
		return 0, fmt.Errorf("database schema version %d is not supported (this craft supports up to %d): upgrade craft", v, len(migrations))
	}
	return v, nil
}

func isBusy(err error) bool {
	var e *sqlite.Error
	return errors.As(err, &e) && e.Code()&0xff == sqlite3.SQLITE_BUSY
}

func isForeignKey(err error) bool {
	var e *sqlite.Error
	return errors.As(err, &e) && e.Code() == sqlite3.SQLITE_CONSTRAINT_FOREIGNKEY
}
