using LinearAlgebra, Statistics, StatsBase, Distributions, JuMP, DelimitedFiles
using Gurobi, Random, Ipopt, Mosek, MosekTools, Convex, SCS, SCIP, CSV, DataFrames
gurobi_env = Gurobi.Env()

# function warmstart()
#     m1 = Model(Mosek.Optimizer)
#     set_attribute(m1, "QUIET", true)

#     m2 = Model(() -> Gurobi.Optimizer(gurobi_env))
#     set_optimizer_attribute(m2, "OutputFlag", 0)
#     @variable(m1, x1>=0)
#     @variable(m2, x2>=0)
#     @constraint(m1, x1 <= 5)
#     @constraint(m2, x2 <= 5)
#     @objective(m1, Max, x1)
#     @objective(m2, Max, x2)
#     optimize!(m1)
#     optimize!(m2)
# end
# warmstart()


function F(x)
    return log(sum(exp(xi) for xi in x))
end

function somewhat_integer(x, δ, integers)
    if all([(x[i] > round(x[i]) - δ && x[i] < round(x[i]) + δ) for i in integers])
        return true
    end
    return false
end

function temp_constraints(x, δ, integers, C, d)
    C = deepcopy(C)
    d = deepcopy(d)
    for i in integers
        if (x[i] > round(x[i]) - δ && x[i] < round(x[i]) + δ)
            vec_l = zeros(size(C, 2))
            vec_l[i] = 1
            C = vcat(C, vec_l')
            d = vcat(d, round(x[i]))
            
            vec_r = zeros(size(C, 2))
            vec_r[i] = -1
            C = vcat(C, vec_r')
            d = vcat(d, -round(x[i]))
        end
    end
    return C, d
end


function generate_hyperplane_eigen(x_opt,X_opt)
    n_x = size(X_opt,1)
    Y = X_opt .- x_opt*x_opt'
    (λ,U) = eigen(Y)
    f = U[:,n_x]
    l = f'*x_opt
    return f, l
end

function calculate_mc_input(x,y,U)
    X = [x]
    for j in 1:size(y)[1]
        if y[j] == 0
            push!(X,x)
        else
            push!(X,U[:,j]/y[j])
        end
    end
    return X
end

function calculate_different_vectors(X,x)
    Y = x
    for i in 1:length(X)
        if norm(X[i] .- x) > 1e-3
            Y = hcat(Y,X[i])
        end
    end
    return Y
end


function solve_rpt_relaxation_lse(C,d,use_lmi, integers, is_binary, δ)
    L,n = size(C)
    m1 = Model(Mosek.Optimizer)
    set_attribute(m1, "QUIET", true)
    @variable(m1, x[1:n]>=0)
    @variable(m1, y[1:n]>=0)
    @variable(m1, w[1:n])
    @variable(m1, X[1:n,1:n]>=0, Symmetric)
    @variable(m1, Y[1:n,1:n]>=0, Symmetric)
    @variable(m1, W[1:n,1:n], Symmetric)
    @variable(m1, U[1:n,1:n]>=0)
    @variable(m1, Q[1:n,1:n])
    @variable(m1, P[1:n,1:n])
    @variable(m1, x_aux_1[1:n,1:n])
    @variable(m1, y_aux_1[1:n,1:n])
    @variable(m1, Y_aux_1[1:n,1:n])
    @variable(m1, U_aux_1[1:n,1:n])
    @variable(m1, Q_aux_1[1:n,1:n])
    @variable(m1, P_aux_1[1:n,1:n])

    if is_binary
        for i in integers
            @constraint(m1, x[i] == X[i,i])
            for j in integers
                if i != j
                    @constraint(m1, X[i, j] <= x[i])
                    @constraint(m1, X[i, j] <= x[j])
                    @constraint(m1, x[i] + x[j] - 1 <= X[i, j])
                end
            end
        end
    end
    
    @constraint(m1, [i in 1:n], x_aux_1[:,i] .== x)
    @constraint(m1, [i in 1:n], y_aux_1[:,i] .== y)
    @constraint(m1, Y_aux_1 .== Y)
    @constraint(m1, U_aux_1 .== U)
    @constraint(m1, Q_aux_1 .== Q)
    @constraint(m1, P_aux_1 .== P)

    @constraint(m1, [i in 1:n], W[i,i] >= 0)

    @constraint(m1, C*x .<= d .+ δ)
    @constraint(m1, [j in 1:n], C*X[:,j] .<= x[j]*d)
    @constraint(m1, [j in 1:n], C*U[:,j] .<= y[j]*d)
    @constraint(m1, d*x'*C' .+ C*x*d' .<= C*X*C' .+ d*d')
    @constraint(m1, [i in 1:n], [w[i], y[i], 1] in MOI.ExponentialCone())
    @constraint(m1, [i in 1:n, j in 1:n], [Q_aux_1[j,i], U_aux_1[j,i], x_aux_1[j,i]] in MOI.ExponentialCone())
    @constraint(m1, [i in 1:n, j in 1:n], [P_aux_1[j,i], Y_aux_1[i,j], y_aux_1[j,i]] in MOI.ExponentialCone())
    @constraint(m1, [i in 1:n, j in 1:L], [d[j]*w[i] - C[j,:]'*Q[:,i],
                                           d[j]*y[i] - C[j,:]'*U[:,i],
                                           d[j] - C[j,:]'*x] in MOI.ExponentialCone())
    @constraint(m1, [i in 1:n, j in i:n], [P[i,j]+P[j,i],Y[i,j],1] in MOI.ExponentialCone())

    @constraint(m1, sum(y[i] for i in 1:n) == 1)
    @constraint(m1, sum(U[:,i] for i in 1:n) == x)
    @constraint(m1, sum(Y[:,i] for i in 1:n) == y)
    @constraint(m1, sum(P[i,:] for i in 1:n) == w)

    if use_lmi
        @constraint(m1, [X U Q x; U' Y P y; Q' P' W w; x' y' w' 1] in PSDCone())
    end


    @objective(m1, Min, -tr(U) - sum(w[i] for i in 1:n))
    optimize!(m1)

    if termination_status(m1) == MOI.OPTIMAL || termination_status(m1) == MOI.SLOW_PROGRESS
        return true, JuMP.value.(x), JuMP.value.(y), JuMP.value.(X), JuMP.value.(Y), JuMP.value.(U), objective_value(m1)
    else
        return false, zeros(n), zeros(n), zeros(n,n), zeros(n,n), zeros(n,n), 1e6
    end
end

function solve_inner_x_lse(y,C,d)
    n = size(C,2)
    m1 = Model(() -> Gurobi.Optimizer(gurobi_env))
    set_optimizer_attribute(m1, "OutputFlag", 0)
    @variable(m1, x[1:n]>=0)
    @constraint(m1, C*x .<= d)
    @objective(m1, Min, -x'*y)
    optimize!(m1)
    return JuMP.value.(x)
end

function solve_inner_y_lse(x)
    n = size(x,1)
    m1 = Model(Mosek.Optimizer)
    set_attribute(m1, "QUIET", true)
    @variable(m1, y[1:n]>=0)
    @variable(m1, w[1:n])
    @constraint(m1, sum(y[i] for i in 1:n) == 1)
    @constraint(m1, [i in 1:n], [w[i], y[i], 1] in MOI.ExponentialCone())
    @objective(m1, Min, -x'*y - sum(w[i] for i in 1:n))
    optimize!(m1)
    return JuMP.value.(y)
end


function branch(x_cur, X_cur, C, d, integers, δ)
    is_bin = 0
    if !somewhat_integer(x_cur, δ, integers) # if at least one variable not integer branch
        ind = argmax([abs(x_cur[i] - round(x_cur[i])) for i in integers])
        f = zeros(size(C, 2))
        f[ind] = 1
        f_r, l_r, f_l, l_l  = -f, - ceil(x_cur[ind]), f, floor(x_cur[ind])
        C_r, d_r, C_l, d_l = vcat(C,f_r'), vcat(d,l_r), vcat(C,f_l'), vcat(d,l_l)
        is_bin = 1
    else
        if is_mixed
            x_partial = x_cur[last(integers) + 1:length(x_cur)]
            X_partial = X_cur[last(integers) + 1:length(x_cur), last(integers) + 1:length(x_cur)]
            f_opt, l_opt = generate_hyperplane_eigen(x_partial,X_partial)
            f_opt = vcat(zeros(length(integers)), f_opt)
        else
            f_opt, l_opt = generate_hyperplane_eigen(x_cur,X_cur)
        end
        # f_opt, l_opt = generate_hyperplane_eigen(x_cur,X_cur)
        f_r, l_r, f_l, l_l  = f_opt, l_opt, -f_opt, -l_opt
        C_r, d_r, C_l, d_l = vcat(C,f_r'), vcat(d,l_r), vcat(C,f_l'), vcat(d,l_l)
    end
    return C_r, d_r, C_l, d_l, is_bin
end

function mc_lse(x,C,d)
    y = solve_inner_y_lse(x)
    eps = 1
    while abs(eps) > 0.001
        Ub = -x'*y + sum(y[i]*log(y[i]) for i in 1:n)
        x = solve_inner_x_lse(y,C,d)
        y = solve_inner_y_lse(x)
        Ubx = -x'*y + sum(y[i]*log(y[i]) for i in 1:n)
        eps = Ubx - Ub
    end

    x_mc, y_mc = x, y
    return x_mc, -x_mc'*y_mc + sum(y_mc[i]*log(y_mc[i]) for i in 1:n)
end

function solve_child(UB, x_ub, C, d, use_lmi, integers, is_binary)
    res, x_lb, y_lb, X_lb, Y_lb, U_lb, lb = solve_rpt_relaxation_lse(C,d,use_lmi, integers, is_binary, δ)
    if res
        X = calculate_mc_input(x_lb,y_lb,U_lb)
        ub_i, x_ub_i = lse_ub(X, C, d, δ, integers, is_mixed)
        if ub_i < UB
            UB = ub_i
            x_ub = x_ub_i
        end
    end
    return res, lb, x_lb, X_lb, UB, x_ub 
end


function lse_ub(X, C, d, δ, integers, is_mixed)
    ub = Inf
    x_ub = zeros(size(C, 2))
    for xi in X
        if somewhat_integer(xi, δ, integers)
            x_bin = xi
        else
            x_temp = copy(xi)
            for i in integers
                x_temp[i] = round(xi[i])
            end
            x_bin = x_temp
        end
        if sum(C*x_bin .<= d) == size(d, 1) 
            if is_mixed
                C_temp, d_temp = temp_constraints(x_bin, δ, integers, C, d)
                x_ub_i, ub_i = mc_lse(x_bin, C_temp, d_temp)
            else
                ub_i = - F(x_bin)
                x_ub_i = x_bin
            end
            if ub_i < ub
                ub = ub_i
                x_ub = x_ub_i
            end
            if is_mixed && ub < Inf
                return ub, x_ub
            end
        end
    end
    return ub, x_ub
end

function rpt_bb_lse(C_init,d_init,δ,use_lmi, is_binary, is_mixed)
    n_int = size(C_init, 2)
    if is_mixed
        n_int = Int64(floor(n_int/2))
    end
    integers = [i for i in 1:n_int]

    t0_1 = time_ns()
    total_time = 0.0
    C, d = C_init, d_init
    bin_hyper = 0
    eigen_hyper = 0

    # add binary constraints to the binary variables
    for i in integers
        if is_binary
            pvec = zeros(size(C, 2))
            pvec[i] = 1
            C = vcat(C, pvec')
            d = vcat(d, 1)
        end
        nvec = zeros(size(C, 2))
        nvec[i] = -1
        C = vcat(C, nvec')
        d = vcat(d, 0)
    end

    # Root Node
    res_root, x_lb, y_lb, X_lb, Y_lb, U_lb, lb = solve_rpt_relaxation_lse(C,d,use_lmi, integers, is_binary, δ)
    X = calculate_mc_input(x_lb,y_lb,U_lb)

    ub, x_ub = lse_ub(X, C, d, δ, integers, is_mixed)
    x_cur, X_cur = x_lb, X_lb
    UB, LB = ub, lb

    nodes_list = []   
    while total_time < 3600

        # println(LB, " ", UB)
        if UB - LB < δ
            println("here")
            break
        end

        C_r, d_r, C_l, d_l, is_bin = branch(x_cur, X_cur, C, d, integers, δ)
        bin_hyper += is_bin
        eigen_hyper += 1 - is_bin
        res_r, lb_r, x_lb_r, X_lb_r, UB, x_ub  = solve_child(UB, x_ub, C_r, d_r, use_lmi, integers, is_binary)
        res_l, lb_l, x_lb_l, X_lb_l, UB, x_ub  = solve_child(UB, x_ub, C_l, d_l, use_lmi, integers, is_binary)
        if res_r && lb_r <= UB + δ
            push!(nodes_list,[lb_r,x_lb_r, X_lb_r,C_r,d_r])
        end

        if res_l && lb_l <= UB + δ
            push!(nodes_list,[lb_l,x_lb_l, X_lb_l,C_l,d_l])
        end
        


        if isempty(nodes_list)
            break
        else
            ind = argmin([nodes_list[i][1] for i in 1:length(nodes_list)])
            cur_node = nodes_list[ind]
            deleteat!(nodes_list, ind)
            LB, x_cur, X_cur, C, d = cur_node
        end
        t0_2 = time_ns()
        total_time = (t0_2-t0_1)*10^(-9)
    end
    return x_ub, UB, bin_hyper, eigen_hyper
end

#######################     Experiments     ##########################

δ = 1e-4
use_lmi = true
is_binary = false
is_mixed = true


obj_vals_total = []
times_total = []
tree_depths_total = []
binary_depths_total = []
eigen_depths_total = []
# Instance 1
problem1 = true
if problem1
    n = 10
    C_mat = CSV.read("../Data/LSE/LogSumExp_C_10_20.csv", DataFrame, header = false)
    d_mat = CSV.read("../Data/LSE/LogSumExp_d_10_20.csv", DataFrame, header = false)
    C_mat = Matrix(C_mat[:,:])
    d_mat = Matrix(d_mat[:,:])
    obj_vals, times, tree_depths = [], [], []
    binary_depths = []
    eigen_depths = []
    i, cnt = 1, 1
    while i < 5*n
        C = C_mat[:,i:i+n-1]
        d = d_mat[:,cnt]
        t1 = time_ns()
        x_opt, obj_opt, bin_branch, eigen_branch = rpt_bb_lse(C,d,δ,use_lmi, is_binary, is_mixed)
        # display(x_opt)
        t2 = time_ns()
        total_time = (t2-t1)*10^(-9)
        push!(obj_vals,obj_opt)
        push!(times,total_time)
        push!(binary_depths, bin_branch)
        push!(eigen_depths, eigen_branch)

        global i += n
        global cnt += 1
    end
    push!(obj_vals_total, -mean(obj_vals))
    push!(times_total, mean(times))
    push!(binary_depths_total, mean(binary_depths))
    push!(eigen_depths_total, mean(eigen_depths))
end

# Instance 2
problem2 = true
if problem2
    n = 40
    C_mat = CSV.read("../Data/LSE/LogSumExp_C_40_80.csv", DataFrame, header = false)
    d_mat = CSV.read("../Data/LSE/LogSumExp_d_40_80.csv", DataFrame, header = false)
    C_mat = Matrix(C_mat[:,:])
    d_mat = Matrix(d_mat[:,:])
    obj_vals, times, tree_depths = [], [], []
    binary_depths = []
    eigen_depths = []
    i, cnt = 1, 1
    while i < 5*n
        C = C_mat[:,i:i+n-1]
        d = d_mat[:,cnt]
        t1 = time_ns()
        x_opt, obj_opt, bin_hyp, eigen_hyp = rpt_bb_lse(C,d,δ,use_lmi, is_binary, is_mixed)
        # display(x_opt)
        t2 = time_ns()
        total_time = (t2-t1)*10^(-9)
        push!(obj_vals,obj_opt)
        push!(times,total_time)
        push!(binary_depths, bin_hyp)
        push!(eigen_depths, eigen_hyp)
        global i += n
        global cnt += 1
    end
    push!(obj_vals_total, -mean(obj_vals))
    push!(times_total, mean(times))
    push!(binary_depths_total, mean(binary_depths))
    push!(eigen_depths_total, mean(eigen_depths))
end

# Instance 3
problem3 = true
if problem3
    n = 10
    C_mat = CSV.read("../Data/LSE/LogSumExp_C_10_100.csv", DataFrame, header = false)
    d_mat = CSV.read("../Data/LSE/LogSumExp_d_10_100.csv", DataFrame, header = false)
    C_mat = Matrix(C_mat[:,:])
    d_mat = Matrix(d_mat[:,:])
    obj_vals, times, tree_depths = [], [], []
    binary_depths= []
    eigen_depths= []
    i, cnt = 1, 1
    while i < 5*n
        C = C_mat[:,i:i+n-1]
        d = d_mat[:,cnt]
        t1 = time_ns()
        x_opt, obj_opt, bin_hyp, eigen_hyp = rpt_bb_lse(C,d,δ,use_lmi, is_binary, is_mixed)
        t2 = time_ns()
        total_time = (t2-t1)*10^(-9)
        push!(obj_vals,obj_opt)
        push!(times,total_time)
        push!(binary_depths, bin_hyp)
        push!(eigen_depths, eigen_hyp)
        global i += n
        global cnt += 1
    end
    push!(obj_vals_total, -mean(obj_vals))
    push!(times_total, mean(times))
    push!(binary_depths_total, mean(binary_depths))
    push!(eigen_depths_total, mean(eigen_depths))
end

# Instance 4
problem4 = true
if problem4
    n = 20
    C_mat = CSV.read("../Data/LSE/LogSumExp_C_20_20.csv", DataFrame, header = false)
    d_mat = CSV.read("../Data/LSE/LogSumExp_d_20_20.csv", DataFrame, header = false)
    C_mat = Matrix(C_mat[:,:])
    d_mat = Matrix(d_mat[:,:])
    obj_vals, times, tree_depths = [], [], []
    binary_depths = []
    eigen_depths = []
    i, cnt = 1, 1
    while i < 5*n
        C = C_mat[:,i:i+n-1]
        d = d_mat[:,cnt]
        t1 = time_ns()
        x_opt, obj_opt, bin_hyp, eigen_hyp= rpt_bb_lse(C,d,δ,use_lmi, is_binary, is_mixed)
        t2 = time_ns()
        total_time = (t2-t1)*10^(-9)
        push!(obj_vals,obj_opt)
        push!(times,total_time)
        push!(binary_depths, bin_hyp)
        push!(eigen_depths, eigen_hyp)
        global i += n
        global cnt += 1
    end
    push!(obj_vals_total, -mean(obj_vals))
    push!(times_total, mean(times))
    push!(binary_depths_total, mean(binary_depths))
    push!(eigen_depths_total, mean(eigen_depths))
end


# Instance 5
problem5 = true
if problem5
    n = 50
    C_mat = CSV.read("../Data/LSE/LogSumExp_C_50_50.csv", DataFrame, header = false)
    d_mat = CSV.read("../Data/LSE/LogSumExp_d_50_50.csv", DataFrame, header = false)
    C_mat = Matrix(C_mat[:,:])
    d_mat = Matrix(d_mat[:,:])
    obj_vals, times, tree_depths = [], [], []
    i, cnt = 1, 1
    while i < 5*n
        C = C_mat[:,i:i+n-1]
        d = d_mat[:,cnt]
        t1 = time_ns()
        x_opt, obj_opt, bin_hyp, eigen_hyp = rpt_bb_lse(C,d,δ,use_lmi, is_binary, is_mixed)
        t2 = time_ns()
        total_time = (t2-t1)*10^(-9)
        push!(obj_vals,obj_opt)
        push!(times,total_time)
        push!(binary_depths, bin_hyp)
        push!(eigen_depths, eigen_hyp)
        global i += n
        global cnt += 1
    end
    push!(obj_vals_total, -mean(obj_vals))
    push!(times_total, mean(times))
    push!(binary_depths_total, mean(binary_depths))
    push!(eigen_depths_total, mean(eigen_depths))
end

results = DataFrame("Instance"=>1:length(obj_vals_total), "Obj_Val"=>obj_vals_total, "Time"=>times_total, "Binary Depth"=>binary_depths_total, "Eigen Depth" => eigen_depths_total)

display(results)
