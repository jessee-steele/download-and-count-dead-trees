# ggplot2 version of or_stable_nirv_spaghetti.py: one line per hectare (500 random hectares per
# group) showing its dead-tree count across the Oregon NAIP years, for hectares whose
# date-matched Landsat NIRv stayed within +-0.02 from 2012 to 2022; panels = groups by
# dead-tree change 2012 -> 2022 (All, increased > +5, stable +-5, decreased < -5).
#
# Input: or_stable_nirv_spaghetti.csv (same folder by default), long format:
#   group, group_hectares, hectare_id, x, y (EPSG:5070 cell centre), year, n_trees, nirv_matched
# Output: or_stable_nirv_spaghetti_ggplot.png / .pdf beside the CSV. Needs ggplot2.
#
# Usage:  Rscript or_stable_nirv_spaghetti.R [path/to/or_stable_nirv_spaghetti.csv]

library(ggplot2)

args <- commandArgs(trailingOnly = TRUE)
csv  <- if (length(args) >= 1) args[1] else "or_stable_nirv_spaghetti.csv"
d    <- read.csv(csv, fileEncoding = "UTF-8", check.names = FALSE)
out_dir <- dirname(normalizePath(csv))

# ---- settings to tweak ---------------------------------------------------------------
y_var       <- "n_trees"          # or "nirv_matched" to follow each hectare's NIRv instead
y_lab       <- "Dead trees per hectare (n_trees)"
sqrt_y      <- FALSE              # TRUE: square-root y-axis (spreads out the many low counts)
free_y      <- FALSE              # TRUE: each panel gets its own y range
line_alpha  <- 0.18
line_width  <- 0.25
groups <- unique(d$group)         # panel order as in the CSV: All, increased, stable, decreased
pal    <- setNames(c("#1f1f1d", "#e07b28", "#2a78d6", "#1a9e77"), groups)
# ---------------------------------------------------------------------------------------

d$group <- factor(d$group, levels = groups)
d$val   <- d[[y_var]]
years   <- sort(unique(d$year))

# panel titles: short name, sample size of total hectares, rule
n_samp <- tapply(d$hectare_id, d$group, function(h) length(unique(h)))
n_tot  <- tapply(d$group_hectares, d$group, `[`, 1)
rule   <- ifelse(grepl("\\(", groups), sub("^[^(]*", "", groups), "")
strip  <- setNames(sprintf("%s\n%d of %s ha %s", sub(" \\(.*$", "", groups), n_samp[groups],
                           format(n_tot[groups], big.mark = ",", trim = TRUE), rule), groups)

means <- aggregate(val ~ group + year, data = d, FUN = mean)

p <- ggplot(d, aes(year, val)) +
  geom_line(aes(group = hectare_id, colour = group), linewidth = line_width, alpha = line_alpha) +
  geom_line(data = means, colour = "#fcfcfb", linewidth = 2.6) +                  # halo
  geom_line(data = means, colour = "#1f1f1d", linewidth = 1.2) +
  geom_point(data = means, colour = "#1f1f1d", fill = "#1f1f1d", size = 2, shape = 21, stroke = 0.8) +
  facet_wrap(~ group, nrow = 1, labeller = as_labeller(strip), scales = if (free_y) "free_y" else "fixed") +
  scale_colour_manual(values = pal, guide = "none") +
  scale_x_continuous(breaks = years, labels = ifelse(years == 2014, "", years)) +
  labs(title = "OR: individual hectares with stable NIRv 2012–2022",
       subtitle = paste0("One line per hectare (random sample); bold = mean of the sampled hectares; ",
                         "date-matched NIRv change within ±0.02; groups by dead-tree change 2012→2022"),
       x = "NAIP year", y = y_lab) +
  theme_minimal(base_size = 11) +
  theme(plot.background   = element_rect(fill = "#fcfcfb", colour = NA),
        panel.grid.minor  = element_blank(),
        panel.grid.major  = element_line(colour = "#e4e3df", linewidth = 0.3),
        axis.line         = element_line(colour = "#6b6b66", linewidth = 0.3),
        axis.text         = element_text(colour = "#6b6b66"),
        strip.text        = element_text(hjust = 0, face = "bold", colour = "#1f1f1d"),
        panel.spacing     = unit(1.2, "lines"),
        plot.title        = element_text(colour = "#1f1f1d", size = 13),
        plot.subtitle     = element_text(colour = "#6b6b66", size = 9),
        plot.title.position = "plot")
p <- p + if (sqrt_y) scale_y_sqrt(limits = c(0, NA), expand = expansion(mult = c(0, 0.03))) else
              scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(0, 0.03)))

png_out <- file.path(out_dir, "or_stable_nirv_spaghetti_ggplot.png")
ggsave(png_out, p, width = 14, height = 4.8, dpi = 200, bg = "#fcfcfb")
ggsave(sub("\\.png$", ".pdf", png_out), p, width = 14, height = 4.8, bg = "#fcfcfb", device = cairo_pdf)
message("wrote ", png_out)
