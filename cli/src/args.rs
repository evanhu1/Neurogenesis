use anyhow::{anyhow, bail, Result};
use views::output::Format;

pub(super) fn required<'a>(
    args: &mut impl Iterator<Item = &'a str>,
    flag: &str,
    expected: &str,
) -> Result<&'a str> {
    args.next()
        .ok_or_else(|| anyhow!("{flag} needs {expected}"))
}

pub(super) struct RunOptions {
    pub report_every: u64,
    pub threads: Option<u32>,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            report_every: views::DEFAULT_REPORT_EVERY,
            threads: None,
        }
    }
}

impl RunOptions {
    pub fn consume<'a>(
        &mut self,
        flag: &str,
        args: &mut impl Iterator<Item = &'a str>,
    ) -> Result<bool> {
        match flag {
            "--report-every" => {
                self.report_every = required(args, flag, "a value")?.parse()?;
                if self.report_every == 0 {
                    bail!("--report-every must be >= 1");
                }
            }
            "--threads" => {
                let threads = required(args, flag, "a value")?.parse()?;
                if threads == 0 {
                    bail!("--threads must be >= 1");
                }
                self.threads = Some(threads);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

pub(super) fn take_format<'a>(default: Format, args: &[&'a str]) -> (Format, Vec<&'a str>) {
    let mut fmt = default;
    let mut rest = Vec::with_capacity(args.len());
    for &a in args {
        match a {
            "--json" => fmt = Format::Json,
            "--text" => fmt = Format::Text,
            _ => rest.push(a),
        }
    }
    (fmt, rest)
}
