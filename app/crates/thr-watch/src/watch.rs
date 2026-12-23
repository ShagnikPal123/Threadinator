//! Turns one look a second into calm decisions: 5 seconds heavy before acting, 30 quiet seconds
//! before coming back. Time comes in from outside, so tests need no waiting.
use crate::programs::Seen;
use crate::rule::{Call, Choice, Priority, Program, Room};
use serde::Serialize;
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Each look covers the second before it, so the fifth heavy look comes 4 seconds after the first.
/// A little less, because looks are never exactly a second apart.
const HEAVY_FOR: Duration = Duration::from_millis(3900);
const QUIET_FOR: Duration = Duration::from_secs(30);
const LONGEST_WAIT: Duration = Duration::from_secs(600);
/// A program that was already working when you loaded a model does not push it out again.
const LOAD_SLACK: Duration = Duration::from_secs(2);
/// If we were away for longer than this between looks, "in a row" no longer holds.
const GAP: Duration = Duration::from_secs(4);

/// The strongest call right now, and the program behind it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Verdict {
    pub call: Call,
    pub key: String,
    pub name: String,
}

struct Spell {
    since: Option<Instant>,
    /// When it last counted as heavy for long enough.
    last: Option<Instant>,
    /// It was already heavy when you loaded the model yourself.
    accepted: bool,
    /// High and normal programs keep the model away, low ones do not.
    counts: bool,
}

pub struct Watch {
    spells: HashMap<String, Spell>,
    loaded_until: Option<Instant>,
    looked: Option<Instant>,
    unloaded: Option<Instant>,
    wait: Duration,
}

impl Default for Watch {
    fn default() -> Self {
        Watch {
            spells: HashMap::new(),
            loaded_until: None,
            looked: None,
            unloaded: None,
            wait: QUIET_FOR,
        }
    }
}

impl Watch {
    /// You loaded a model yourself. Your last word wins over what is already running.
    pub fn you_loaded(&mut self, now: Instant) {
        self.loaded_until = Some(now + LOAD_SLACK);
        self.wait = QUIET_FOR;
        self.unloaded = None;
        for s in self.spells.values_mut() {
            s.accepted = s.since.is_some();
        }
    }

    /// We unloaded. If that happens again soon, wait twice as long, so nothing goes in and out all day.
    pub fn we_unloaded(&mut self, now: Instant) {
        let again = self.unloaded.is_some_and(|u| now - u < LONGEST_WAIT);
        self.wait = if again {
            (self.wait * 2).min(LONGEST_WAIT)
        } else {
            QUIET_FOR
        };
        self.unloaded = Some(now);
    }

    pub fn step(
        &mut self,
        now: Instant,
        seen: &Seen,
        room: Room,
        choice: impl Fn(&str) -> Option<Choice>,
    ) -> Option<Verdict> {
        let gap = self.looked.is_some_and(|l| now - l > GAP);
        self.looked = Some(now);
        for (key, s) in &mut self.spells {
            if gap || !seen.programs.iter().any(|p| p.key == *key) {
                s.since = None; // closed
            }
        }
        let mut best: Option<(Call, f32, &Program)> = None;
        for p in &seen.programs {
            let choice = choice(&p.key);
            if choice == Some(Choice::Never) {
                self.spells.remove(&p.key);
                continue;
            }
            let always = choice == Some(Choice::Always);
            if !always && !p.heavy() {
                if let Some(s) = self.spells.get_mut(&p.key) {
                    s.since = None;
                }
                continue;
            }
            let s = self.spells.entry(p.key.clone()).or_insert(Spell {
                since: None,
                last: None,
                accepted: false,
                counts: true,
            });
            s.counts = always || p.priority() > Priority::Low;
            if s.since.is_none() {
                s.since = Some(now);
                let rested = s.last.is_none_or(|l| now - l > QUIET_FOR);
                s.accepted = (s.accepted && !rested) || self.loaded_until.is_some_and(|l| now <= l);
            }
            if !always && now - s.since.unwrap() < HEAVY_FOR {
                continue;
            }
            s.last = Some(now);
            if s.accepted {
                continue;
            }
            let call = p.call(room, choice);
            let load = p.gpu.max(p.cpu);
            if best.is_none_or(|(c, l, _)| (call, load) > (c, l)) {
                best = Some((call, load, p));
            }
        }
        self.spells
            .retain(|_, s| s.since.is_some() || s.last.is_some_and(|l| now - l < LONGEST_WAIT));
        best.map(|(call, _, p)| Verdict {
            call,
            key: p.key.clone(),
            name: p.description.clone(),
        })
    }

    /// True when nothing that matters has been heavy for long enough to come back.
    pub fn quiet(&self, now: Instant) -> bool {
        self.spells
            .values()
            .filter(|s| s.counts && !s.accepted)
            .all(|s| s.last.is_none_or(|l| now - l >= self.wait))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL: Room = Room {
        vram: Some(0),
        ram: None,
    };
    const ROOMY: Room = Room {
        vram: Some(9_000_000_000),
        ram: None,
    };

    fn program(key: &str, gpu: f32) -> Program {
        Program {
            key: key.into(),
            description: key.into(),
            gpu,
            ..Default::default()
        }
    }

    /// Runs seconds `from..to` with these programs and gives the call of each second.
    fn run(w: &mut Watch, t: Instant, from: u64, to: u64, room: Room, p: &[Program]) -> Vec<Call> {
        let seen = Seen {
            programs: p.to_vec(),
            ..Default::default()
        };
        (from..to)
            .map(|s| {
                w.step(t + Duration::from_secs(s), &seen, room, |_| None)
                    .map_or(Call::Nothing, |v| v.call)
            })
            .collect()
    }

    #[test]
    fn acts_after_5_heavy_seconds_in_a_row() {
        let (mut w, t) = (Watch::default(), Instant::now());
        let busy = [program("blender.exe", 90.0)];
        assert!(
            run(&mut w, t, 0, 4, FULL, &busy)
                .iter()
                .all(|c| *c == Call::Nothing)
        );
        assert_eq!(run(&mut w, t, 4, 6, FULL, &busy), [Call::Now; 2]);
        // A break starts the count again.
        run(&mut w, t, 6, 7, FULL, &[program("blender.exe", 1.0)]);
        assert!(
            run(&mut w, t, 7, 11, FULL, &busy)
                .iter()
                .all(|c| *c == Call::Nothing)
        );
    }

    #[test]
    fn a_light_game_never_unloads_the_model() {
        let (mut w, t) = (Watch::default(), Instant::now());
        let mut game = program("tiny.exe", 12.0);
        game.folder = r"C:\Steam\steamapps\common\Tiny".into();
        assert_eq!(game.priority(), Priority::High);
        assert!(
            run(&mut w, t, 0, 3600, FULL, &[game])
                .iter()
                .all(|c| *c == Call::Nothing)
        );
    }

    #[test]
    fn with_room_for_both_it_only_says_so() {
        let (mut w, t) = (Watch::default(), Instant::now());
        let busy = [program("blender.exe", 90.0)];
        assert_eq!(
            *run(&mut w, t, 0, 60, ROOMY, &busy).iter().max().unwrap(),
            Call::Note
        );
    }

    #[test]
    fn comes_back_after_30_quiet_seconds_then_waits_longer() {
        let (mut w, t) = (Watch::default(), Instant::now());
        let at = |s| t + Duration::from_secs(s);
        run(&mut w, t, 0, 10, FULL, &[program("blender.exe", 90.0)]); // last heavy at 9
        run(&mut w, t, 10, 40, ROOMY, &[program("blender.exe", 0.0)]);
        w.we_unloaded(at(9));
        assert!(!w.quiet(at(38)));
        assert!(w.quiet(at(39)));
        w.we_unloaded(at(50)); // again within 10 minutes
        assert!(!w.quiet(at(39)));
        assert!(w.quiet(at(69)));
        w.you_loaded(at(70));
        assert!(w.quiet(at(39))); // back to 30 seconds
    }

    #[test]
    fn a_short_spike_does_not_keep_the_model_away() {
        let (mut w, t) = (Watch::default(), Instant::now());
        run(&mut w, t, 0, 3, ROOMY, &[program("chrome.exe", 80.0)]);
        assert!(w.quiet(t + Duration::from_secs(3)));
    }

    #[test]
    fn your_own_load_wins_over_what_is_already_running() {
        let (mut w, t) = (Watch::default(), Instant::now());
        let busy = [program("blender.exe", 90.0)];
        w.you_loaded(t);
        assert!(
            run(&mut w, t, 0, 100, FULL, &busy)
                .iter()
                .all(|c| *c == Call::Nothing)
        );
        // The same when it was heavy long before the load.
        let mut w = Watch::default();
        run(&mut w, t, 0, 10, ROOMY, &busy);
        w.you_loaded(t + Duration::from_secs(10));
        assert!(
            run(&mut w, t, 10, 100, FULL, &busy)
                .iter()
                .all(|c| *c == Call::Nothing)
        );
        // After a rest it counts again.
        run(&mut w, t, 100, 140, FULL, &[]);
        assert_eq!(
            *run(&mut w, t, 140, 150, FULL, &busy).last().unwrap(),
            Call::Now
        );
    }

    #[test]
    fn low_priority_programs_do_not_keep_the_model_away() {
        let (mut w, t) = (Watch::default(), Instant::now());
        let calls = run(&mut w, t, 0, 10, FULL, &[program("updater.exe", 90.0)]);
        assert_eq!(*calls.last().unwrap(), Call::Note);
        assert!(w.quiet(t + Duration::from_secs(10)));
    }

    #[test]
    fn choices_win_and_always_does_not_wait() {
        let (mut w, t) = (Watch::default(), Instant::now());
        let seen = Seen {
            programs: vec![program("tiny.exe", 0.0)],
            ..Default::default()
        };
        let v = w.step(t, &seen, ROOMY, |_| Some(Choice::Always)).unwrap();
        assert_eq!((v.call, v.key.as_str()), (Call::Now, "tiny.exe"));
        let v = w.step(t + Duration::from_secs(1), &seen, FULL, |_| {
            Some(Choice::Never)
        });
        assert_eq!(v, None);
    }
}
