# The factorization and solves of one gradient in the Julia code SVGDADMMSampler.jl
# (https://github.com/luqigroup/SVGDADMMSampler.jl), on the grids of
# scripts/benchmark.py, for the comparison in its figure: lu(A) (UMFPACK), the forward
# solves of every source and the adjoint solves of as many receiver residuals, one BLAS
# thread, median of three after a warm-up. Writes a JSON list to the path given:
#     julia --project=<SVGDADMMSampler.jl> scripts/julia_timing.jl julia_times.json
using SVGDADMMSampler, LinearAlgebra, Statistics
BLAS.set_num_threads(1)

function time_size(n; freq = 4.0, ns = 50)
    h = 2000.0 / n
    v = gaussian_lens_model(; n = (n, n), background = 2.0, contrast = 0.6, width_x = 0.25,
                            width_z = 0.5, spacing_km = h / 1000)
    grid = PMLGrid((n, n), (h, h); pml = 20)
    stencil = optimal_stencil(grid_density_range(minimum(v), maximum(v), h, freq, freq)...)
    template = helmholtz_template(grid, stencil, PMLProfile(a0 = 1.79, f0 = 1.0), freq)
    acq = transmission_acquisition(grid; n_sources = ns, receiver_stride = 1)
    m = pad(grid, vec(velocity_to_slowness(v)))
    S = ricker_weight(freq, 6.0) .* Matrix{ComplexF64}(source_operator(acq))
    R = receiver_operator(acq)
    function gradient_solves()
        F = factorize_helmholtz(template, m)
        U = solve_forward(F, S)
        solve_adjoint(F, Matrix(R' * (R * U)))
    end
    gradient_solves()
    t = median([@elapsed(gradient_solves()) for _ in 1:3])
    return Dict("n" => n, "unknowns" => prod(grid.ne), "seconds" => t)
end

out = [time_size(n) for n in (100, 200, 300, 400, 600, 800)]
open(ARGS[1], "w") do io
    print(io, "[", join(["{\"n\": $(r["n"]), \"unknowns\": $(r["unknowns"]), \"seconds\": $(r["seconds"])}" for r in out], ", "), "]")
end
println(out)
