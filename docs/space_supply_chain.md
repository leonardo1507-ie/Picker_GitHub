# What makes orbital data centers possible: the supply chain behind the take

*Status as of 26 November 2026. Tickers are Yahoo Finance symbols. Figures for 2026 are equal-weight, in US dollars with dividends, from the close of 2 Jan to 25 Nov 2026, computed by `run_all.py`.*

## The idea and why it is hard

An orbital data center puts AI chips on satellites in a dawn-dusk sun-synchronous orbit. It gets near-constant sunlight, needs no grid connection and uses no water for cooling. Physics sets three bottlenecks:

1. **Heat.** In vacuum, heat can only leave by radiation. One H100-class chip needs about 1.4 m² of radiator at 60 °C, and a 100 MW facility would need at least 2,500 rack-scale radiators ([IEEE Spectrum](https://spectrum.ieee.org/orbital-data-centers-heat)). Solar arrays and radiators can be 65–70% of satellite mass (same source).
2. **Radiation and power.** Commercial GPUs suffer bit flips and latch-ups, so they need shielding or redundancy. Space solar cells lose about 1–3% efficiency a year. Space-grade cells depend on germanium, whose supply is concentrated in China (same source). Google reports its Trillium TPU passed proton-beam testing for a five-year orbit dose ([Google Research blog](https://blog.google/innovation-and-ai/models-and-research/google-research/project-suncatcher-satellite-response/)).
3. **Launch cost.** Google's Suncatcher paper puts cost parity in the mid-2030s, when launch falls below about $200/kg. A JPL preprint argues launch plus build must come to $250–1,000/kg, against about $3,360/kg for Falcon 9 today (research summary in this project; [arXiv 2511.19468](https://arxiv.org/abs/2511.19468)).

## Where the projects stand (November 2026)

| Project | Who | Status |
|---|---|---|
| Starmind / orbital compute | SpaceX (SPCX, listed 12 Jun 2026) | FCC conditional approval for up to 1 million satellites on 25 Nov 2026; deployment "as early as 2028" ([CNBC](https://www.cnbc.com/2026/11/25/spacex-fcc-satellite-approval.html)) |
| Project Suncatcher | Alphabet + Planet Labs (PL) | First TPU prototype launched 1 Oct 2026 and answered from orbit; twin satellites due 2027 |
| Starcloud | Private (Nvidia-backed) | One H100 satellite in orbit since Nov 2025; 88,000-satellite FCC filing; Starcloud-2 slipped to 2027 |
| Project Sunrise | Blue Origin (private) | 51,600-satellite filing; NASA objected |
| Three-Body constellation | ADA Space (HKEX, listed 13 Nov 2026) | 20 computing satellites in orbit |

## The tier map Picker built (decision at the close of 2 Jan 2026)

| Tier | Bottleneck | Holdings | 2026 return | Volatility | Max drawdown |
|---|---|---|---|---|---|
| Spotlight (not held as such) | Hype | RKLB, ASTS, PL, LUNR, RDW | −44.9% | 89% | −76% |
| 1 Launch and integrators (15%) | Mass to orbit, satellite assembly | RKLB, PL, MDA.TO, AIR.PA | −13.3% | 61% | −54% |
| 2 Laser links and ground (20%) | Moving data between satellites | COHR, LITE, CACI, 6965.T, KTOS, GILT | −11.0% | 46% | −42% |
| 3 Power and thermal (20%) | Solar generation, heat rejection | VNP.TO, PH, AME, 5803.T, HEI | +17.0% | 28% | −25% |
| 4 Radiation-tolerant electronics (20%) | Chips that survive orbit | MCHP, ADI, STM, TDY, MRCY, 6723.T | +20.8% | 37% | −33% |
| 5 Materials and substrates (20%) | Germanium, beryllium, composites | MTRN, AXTI, UMI.BR, ATI, HXL, MP | +30.4% | 48% | −38% |

**Reading.** In 2026 the further down the chain, the better the return and, below Tier 2, the lower the volatility. That is the pattern the take predicts. Two cautions apply. First, the model that built the map knew January–June 2026, so treat the return ordering as illustrative, not as evidence. Second, the substrate bottleneck is being engineered around: in September 2026 Rocket Lab released a germanium-free space solar cell at 31.5% efficiency ([pv magazine](https://www.pv-magazine.com/2026/09/11/rocket-lab-launches-lightweight-space-solar-cell-built-without-critical-minerals/)), while 5N Plus is adding about 25% to AZUR SPACE capacity in 2026 ([5N Plus](https://www.5nplus.com/en/news/press-releases/?page=3)).

## Names the map could add as they become eligible

SpaceX (SPCX) and York Space Systems (YSS) were not investable on 2 Jan 2026, and are still below 26 weeks of trading history for the July cohort. SpaceX becomes eligible around December 2026. Firefly (FLY) entered on 6 July. Others worth testing are Teck (germanium from its Trail smelter), Hamamatsu (photodetectors) and SK Hynix and Micron (memory, the most radiation-sensitive component), as the research summary suggests.

## Risks and skeptics

Launch cost would have to fall 7–17× from Falcon 9 levels. Multi-year radiation data for HBM and GPUs is missing. Hardware goes obsolete within a satellite's lifetime, and none of it can be repaired in orbit. Debris and astronomy objections remain. Deutsche Bank Research expects parity only "well into the 2030s" (reported by CNN, Feb 2026). For investors, the space-beta swings of 2026 hit integrators hardest, which is the reason for going down the chain.
