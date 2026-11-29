# Simple Oregon dead-tree time series (ggplot2), three versions:
#   1. or_timeseries_total_ggplot     total number of dead trees per NAIP year
#   2. or_timeseries_median_ggplot    median dead trees per hectare
#   3. or_timeseries_median_pct_ggplot  median dead trees per hectare with percentile "error bars"
#                                      (thick = 25th-75th, thin = 10th-90th percentile across hectares)
# Same 14.3 M water-masked hectares in every year (Oregon common hectares, 2012-2022).
#
# Input: or_timeseries_counts.csv (same folder by default; written by or_timeseries_counts.py):
#   population, year, hectares, total, mean, median, p10, p25, p75, p90
#   population = "all hectares" or "hectares with >= 1 dead tree" (that year)
# Output: png + pdf beside the CSV. Needs ggplot2.
#
# Usage:  Rscript or_timeseries_counts.R [path/to/or_timeseries_counts.csv] [all|ge1]
#         ge1 = charts 2 and 3 over hectares with >= 1 dead tree (file names end in _ge1)

library(ggplot2)

args <- commandArgs(trailingOnly = TRUE)
csv  <- if (length(args) >= 1) args[1] else "or_timeseries_counts.csv"
d    <- read.csv(csv, fileEncoding = "UTF-8", check.names = FALSE)
out_dir <- dirname(normalizePath(csv))

# ---- settings to tweak ---------------------------------------------------------------
line_col   <- "#c62828"                     # red line and points
population <- if (length(args) >= 2 && args[2] == "ge1") "hectares with >= 1 dead tree" else "all hectares"
                                            # charts 2 and 3: "all hectares" or "hectares with >= 1 dead tree"
                                            # (over all hectares the median is only 0-1, since most
                                            #  hectares have no dead trees)
inner_band <- c("p25", "p75")               # thick bar
outer_band <- c("p10", "p90")               # thin bar
width_in <- 7; height_in <- 4.8
# ---------------------------------------------------------------------------------------

years <- sort(unique(d$year))
base_theme <- theme_minimal(base_size = 12) +
  theme(plot.background  = element_rect(fill = "#fcfcfb", colour = NA),
        panel.grid.minor = element_blank(),
        panel.grid.major = element_line(colour = "#e4e3df", linewidth = 0.3),
        axis.line        = element_line(colour = "#6b6b66", linewidth = 0.3),
        axis.text        = element_text(colour = "#6b6b66"),
        plot.title       = element_text(colour = "#1f1f1d", size = 13),
        plot.subtitle    = element_text(colour = "#6b6b66", size = 9),
        plot.title.position = "plot")
# red line + points with a white ring (white point drawn slightly larger underneath)
red_line <- list(geom_line(colour = line_col, linewidth = 1.1),
                 geom_point(colour = "white", size = 4.2),
                 geom_point(colour = line_col, size = 2.6))
x_years <- scale_x_continuous(breaks = years)
save2 <- function(p, name) {
  f <- file.path(out_dir, paste0(name, ".png"))
  ggsave(f, p, width = width_in, height = height_in, dpi = 200, bg = "#fcfcfb")
  ggsave(sub("\\.png$", ".pdf", f), p, width = width_in, height = height_in, bg = "#fcfcfb", device = cairo_pdf)
  message("wrote ", f)
}

# ---- 1. total dead trees --------------------------------------------------------------
tot <- d[d$population == "all hectares", ]
p1 <- ggplot(tot, aes(year, total / 1e6)) + red_line + x_years +
  scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.08))) +
  labs(title = "Oregon: dead trees detected per NAIP year",
       subtitle = sprintf("Same %s water-masked hectares in every year", format(tot$hectares[1], big.mark = ",")),
       x = "Year", y = "Dead trees (millions)") + base_theme
save2(p1, "or_timeseries_total_ggplot")

# ---- 2. median dead trees per hectare -------------------------------------------------
m <- d[d$population == population, ]
sub_pop <- if (population == "all hectares") "all hectares" else "hectares with at least one dead tree in that year"
sfx <- if (population == "all hectares") "" else "_ge1"
p2 <- ggplot(m, aes(year, median)) + red_line + x_years +
  scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0.03, 0.1))) +
  labs(title = "Oregon: median dead trees per hectare",
       subtitle = sprintf("Median over %s; same water-masked hectares every year", sub_pop),
       x = "Year", y = "Dead trees per hectare (median)") + base_theme
save2(p2, paste0("or_timeseries_median_ggplot", sfx))

# ---- 3. median with percentile bars ----------------------------------------------------
p3 <- ggplot(m, aes(year, median)) +
  geom_linerange(aes(ymin = .data[[outer_band[1]]], ymax = .data[[outer_band[2]]]), colour = line_col,
                 alpha = 0.35, linewidth = 0.8) +
  geom_linerange(aes(ymin = .data[[inner_band[1]]], ymax = .data[[inner_band[2]]]), colour = line_col,
                 alpha = 0.6, linewidth = 3) +
  red_line + x_years +
  scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0.02, 0.05))) +
  labs(title = "Oregon: median dead trees per hectare with percentile range",
       subtitle = sprintf("Median over %s\nthick bar = %s–%s, thin bar = %s–%s percentile across hectares",
                          sub_pop, sub("p", "", inner_band[1]), sub("p", "", inner_band[2]),
                          sub("p", "", outer_band[1]), sub("p", "", outer_band[2])),
       x = "Year", y = "Dead trees per hectare") + base_theme
save2(p3, paste0("or_timeseries_median_pct_ggplot", sfx))
