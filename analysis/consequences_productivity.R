# Consequences pilot, topic 1: ggplot2 versions of the productivity / resilience figures.
# Inputs (written by consequences_productivity.py) in _analysis/consequences/productivity/:
#   trajectories.csv   state, index, stratum, year, mean, lo, hi, n, sites
#   dose_response.csv  state, index, metric, stratum, nirv_tercile, mean, lo, hi, n, sites
#   event_study_OR.csv index, onset, rel_year, mean, lo, hi, n, sites
# Usage: module load gcc/11.4.0 openmpi/4.1.4 R/4.5.0; Rscript consequences_productivity.R [nirv|savi]
suppressPackageStartupMessages({ library(ggplot2); library(dplyr) })

args <- commandArgs(trailingOnly = TRUE)
IDX  <- if (length(args)) args[1] else "nirv"
D    <- "/scratch/rxv7nr/naip_pc/_analysis/consequences/productivity"
LAB  <- toupper(IDX); if (IDX == "nirv") LAB <- "NIRv"
INK <- "#1f1f1d"; MUTED <- "#6b6b66"; GRID <- "#e4e3df"; SURF <- "#fcfcfb"
BLUES <- c("#c7dcf3", "#6fa3e3", "#2a78d6", "#0b3d7a")
STRATA <- c(d05_24 = "5–24", d25_49 = "25–49", d50_99 = "50–99", d100p = "≥100")

theme_csq <- function() theme_minimal(base_size = 11) +
  theme(plot.background = element_rect(fill = SURF, colour = NA),
        panel.background = element_rect(fill = SURF, colour = NA),
        panel.grid = element_line(colour = GRID, linewidth = 0.3), panel.grid.minor = element_blank(),
        axis.text = element_text(colour = MUTED), axis.title = element_text(colour = INK),
        plot.title = element_text(face = "bold", colour = INK), plot.title.position = "plot",
        strip.text = element_text(face = "bold", hjust = 0, colour = INK), legend.position = "bottom")

# 1. Trajectories: mortality hectares minus matched local controls, relative to 1990-1999
tr <- read.csv(file.path(D, "trajectories.csv")) |>
  filter(index == IDX) |>
  mutate(stratum = factor(STRATA[stratum], levels = STRATA), state = factor(state, c("OR", "CO")))
p1 <- ggplot(tr, aes(year, mean, colour = stratum, fill = stratum)) +
  annotate("rect", xmin = 1990, xmax = 1999, ymin = -Inf, ymax = Inf, fill = "#efefec") +
  geom_hline(yintercept = 0, colour = MUTED) +
  geom_ribbon(aes(ymin = lo, ymax = hi), alpha = 0.25, colour = NA) +
  geom_line(linewidth = 0.9) +
  facet_wrap(~state, nrow = 1) +
  scale_colour_manual(values = BLUES, name = "Dead trees/ha") +
  scale_fill_manual(values = BLUES, name = "Dead trees/ha") +
  labs(x = "Year", y = paste(LAB, "change vs matched local controls\n(relative to 1990–1999)"),
       title = paste0("Summer ", LAB, " of hectares with NAIP-detected mortality, vs nearby controls"),
       subtitle = "Grey = baseline years; bands = 95 % site-bootstrap intervals; fire-excluded, May–Aug NAIP") +
  theme_csq()
ggsave(file.path(D, paste0("prod_trajectories_", IDX, "_R.png")), p1, width = 12, height = 4.8, dpi = 200, bg = SURF)

# 2. Dose response by NIRv tercile in the NAIP year: maximum drop and current difference (% of baseline)
dr <- read.csv(file.path(D, "dose_response.csv")) |>
  filter(index == IDX, metric %in% c("max_drop_pct", "current_pct")) |>
  mutate(stratum = factor(STRATA[stratum], levels = STRATA),
         nirv_tercile = factor(nirv_tercile, c("Low", "Medium", "High")),
         metric = factor(metric, c("max_drop_pct", "current_pct"),
                         c("Maximum drop since 2000", "Current difference (2022–2024)")),
         state = factor(state, c("OR", "CO")))
p2 <- ggplot(dr, aes(stratum, mean, colour = nirv_tercile, group = nirv_tercile)) +
  geom_hline(yintercept = 0, colour = MUTED) +
  geom_line(linewidth = 0.8, position = position_dodge(0.25)) +
  geom_pointrange(aes(ymin = lo, ymax = hi), position = position_dodge(0.25), size = 0.4) +
  facet_grid(state ~ metric, scales = "free_y") +
  scale_colour_manual(values = BLUES[c(1, 2, 4)], name = "NIRv in NAIP year") +
  labs(x = "Dead trees per hectare (NAIP)", y = paste(LAB, "vs controls (% of baseline)"),
       title = paste0("How much ", LAB, " is lost and how much remains lost")) +
  theme_csq()
ggsave(file.path(D, paste0("prod_dose_response_", IDX, "_R.png")), p2, width = 10, height = 7, dpi = 200, bg = SURF)

# 3. Oregon event study: years relative to the NAIP year mortality was first seen
ev <- read.csv(file.path(D, "event_study_OR.csv")) |>
  filter(index == IDX) |>
  mutate(onset = factor(paste("first seen in NAIP", onset)))
p3 <- ggplot(ev, aes(rel_year, mean, colour = onset, fill = onset)) +
  geom_hline(yintercept = 0, colour = MUTED) +
  geom_vline(xintercept = 0, colour = MUTED, linetype = "dashed") +
  geom_ribbon(aes(ymin = lo, ymax = hi), alpha = 0.2, colour = NA) +
  geom_line(linewidth = 0.9) +
  scale_colour_manual(values = BLUES, name = NULL) + scale_fill_manual(values = BLUES, name = NULL) +
  labs(x = "Years since the NAIP year mortality was first seen", y = paste(LAB, "change vs matched controls"),
       title = paste0("Oregon: ", LAB, " around the onset of mortality")) +
  theme_csq() + guides(colour = guide_legend(nrow = 2))
ggsave(file.path(D, paste0("prod_event_study_OR_", IDX, "_R.png")), p3, width = 8, height = 5, dpi = 200, bg = SURF)
cat("wrote", file.path(D, paste0("prod_*_", IDX, "_R.png")), "\n")
