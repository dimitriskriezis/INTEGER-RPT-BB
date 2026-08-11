using LinearAlgebra, Statistics, StatsBase, Distributions, JuMP, DelimitedFiles
using Gurobi, Random, Ipopt, Mosek, MosekTools, Convex, SCS, SCIP, CSV, DataFrames

# function warmstart()
#     m1 = Model(Mosek.Optimizer)
#     set_attribute(m1, "QUIET", true)

#     m2 = Model(Ipopt.Optimizer)
#     set_silent(m2)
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


function F(P, q, r, x)
    return x' * P * x + q' * x + r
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

function calculate_candidate_vectors(x,X)
    Y = [x]
    for j in 1:size(x)[1]
        if x[j] == 0
            push!(Y,x)
        else
            push!(Y,X[:,j]/x[j])
        end
    end
    return Y
end

function solve_rpt_relaxation_qcqp(C,d,P,q,r,quad_cons_data,use_lmi, integers, is_binary)
    L, n = size(C)
    m1 = Model(Mosek.Optimizer)
    set_attribute(m1, "QUIET", true)
    @variable(m1, x[1:n]>=0)
    @variable(m1, X[1:n,1:n]>=0, Symmetric)

    # binary constraints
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

    @constraint(m1, C*x .<= d)
    @constraint(m1, [j in 1:n], C*X[:,j] .<= x[j]*d)
    @constraint(m1, d*x'*C' .+ C*x*d' .<= C*X*C' .+ d*d')

    quad_cons_data_convex, quad_cons_data_nonconvex = [], []

    for k in quad_cons_data
        P1 = k[1]
        l1, u1 = eigen(P1)
        if sum(l1 .>= 0) == length(l1)
            push!(quad_cons_data_convex,k)
        else
            push!(quad_cons_data_nonconvex,k)
        end
    end

    if length(quad_cons_data_nonconvex) > 0
        for k in quad_cons_data_nonconvex
            P1, q1, r1 = k[1], k[2], k[3]
            @constraint(m1, tr(P1*X) + q1'*x + r1 <= 0)
        end
    end

    if length(quad_cons_data_convex) > 0
        for data_i in quad_cons_data_convex
            Pi, qi, ri = data_i[1], data_i[2], data_i[3]
            for data_j in quad_cons_data_convex
                Pj, qj, rj = data_j[1], data_j[2], data_j[3]
                Q = Pi^(0.5)*X*Pj^(0.5)
                soc_list = [ri*rj+ri*qj'*x+rj*qi'*x+qi'*X*qj,Q[1,1]]
                for i in 1:n
                    for j in 1:n
                        if i != 1 && j != 1
                            push!(soc_list,Q[i,j])
                        end
                    end
                end
                @constraint(m1, soc_list in SecondOrderCone())
            end
            @constraint(m1, [j in 1:L],
                            [-ri*d[j]+ri*C[j,:]'*x-d[j]*qi'*x+qi'*X*C[j,:];
                            d[j]*Pi^(0.5)*x.-Pi^(0.5)*X*C[j,:]] in SecondOrderCone())
            @constraint(m1, [j in 1:n], [-ri*x[j]-qi'*X[:,j];Pi^(0.5)*X[:,j]] in SecondOrderCone())
        end
    end
    if use_lmi
        @constraint(m1, [X  x;  x' 1] in PSDCone())
    end
    @objective(m1, Min, tr(P*X) + q'*x + r)
    optimize!(m1)
    if termination_status(m1) == MOI.OPTIMAL || termination_status(m1) == MOI.SLOW_PROGRESS
        return true, JuMP.value.(x), JuMP.value.(X), objective_value(m1)
    else
        return false, zeros(n), zeros(n,n), 1e6
    end
end

function qcqp_ub_ipopt(C,d,P,q,r,quad_cons_data, x0)
    L, n = size(C)
    m1 = Model(Ipopt.Optimizer)
    set_silent(m1)
    @variable(m1, x[1:n]>=0)
    # if x is feasible 
    if is_qcqp_feasible(C,d,quad_cons_data,x0)
        for j in 1:n
            JuMP.set_start_value(x[j], x0[j])
        end
    end
    @constraint(m1, C*x .<= d)
    for k in quad_cons_data
        P1, q1, r1 = k[1], k[2], k[3]
        @constraint(m1, x'*P1*x + q1'*x + r1 <= 0)
    end
    @objective(m1, Min, x'*P*x + q'*x +r)
    optimize!(m1)
    return objective_value(m1), JuMP.value.(x)
end

function is_qcqp_feasible(C,d,quad_cons_data,x)
    n1 = size(C,1)
    n2 = length(quad_cons_data)
    cnt_lin = sum(C*x .<= d)
    cnt_quad = 0
    for k in quad_cons_data
        P1, q1, r1 = k[1], k[2], k[3]
        if x'*P1*x + q1'*x + r1 <= 0.0
            cnt_quad += 1
        end
    end
    res = (cnt_lin + cnt_quad  == n1 + n2)
    return res
end

function is_qcqp_feasible_relaxed(C,d,quad_cons_data,δ,x)
    n1 = size(C,1)
    n2 = length(quad_cons_data)
    cnt_lin = sum(C*x .<= (d .+ δ))
    cnt_quad = 0
    for k in quad_cons_data
        P1, q1, r1 = k[1], k[2], k[3]
        if x'*P1*x + q1'*x + r1 <= 0.0 + δ
            cnt_quad += 1
        end
    end
    res = (cnt_lin + cnt_quad  == n1 + n2)
    return res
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

function somewhat_integer(x, δ, integers)
    if all([(x[i] > round(x[i]) - δ && x[i] < round(x[i]) + δ) for i in integers])
        return true
    end
    return false
end

function qcqp_ub(X, C, d, P, q, r, δ, quad_cons_data, integers, is_mixed)
    ub = Inf
    x_ub = zeros(size(C, 2))
    for xi in X
        if somewhat_integer(xi, δ, integers)
            x_bin = xi
        else
            x_bin = copy(xi)
            for i in integers
                x_bin[i] = round(xi[i])
            end
        end
        if is_mixed
            C_temp, d_temp = temp_constraints(x_bin, δ, integers, C, d)
            ub_i, x_ub_i = qcqp_ub_ipopt(C_temp,d_temp,P,q,r,quad_cons_data, x_bin)
            if is_qcqp_feasible_relaxed(C_temp, d_temp, quad_cons_data, δ, x_ub_i)
                if ub_i < ub
                    ub = ub_i
                    x_ub = x_ub_i
                end
            end
            if ub < Inf
                return ub, x_ub
            end
        else
            if is_qcqp_feasible_relaxed(C, d, quad_cons_data, δ, x_bin) && sum(x_bin.>=0) == size(x_bin, 1)
                ub_i = F(P, q, r, x_bin)
                x_ub_i = x_bin
                if ub_i < ub
                    ub = ub_i
                    x_ub = x_ub_i
                end
            end
        end
    end
    return ub , x_ub 
end


function solve_child(UB, x_ub, C, d, P, q, r, quad_cons_data, use_lmi, integers, is_binary, is_mixed)
    res, x_lb, X_lb, lb = solve_rpt_relaxation_qcqp(C,d,P,q,r,quad_cons_data,use_lmi, integers, is_binary)
    if res
        X = calculate_candidate_vectors(x_lb,X_lb)
        ub_i, x_ub_i = qcqp_ub(X, C, d, P, q, r, δ, quad_cons_data, integers, is_mixed)
        if ub_i < UB
            UB = ub_i
            x_ub = x_ub_i
        end
    end
    return res, lb, x_lb, X_lb, UB, x_ub
end


function branch(x_cur, X_cur, C, d, integers, δ, UB)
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



function rpt_bb_qcqp(C_init,d_init,P,q,r,quad_cons_data,δ,use_lmi, is_binary, is_mixed)
    n_int = Int64(size(C_init, 2))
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
    res_root, x_lb, X_lb, lb = solve_rpt_relaxation_qcqp(C,d,P,q,r,quad_cons_data,use_lmi, integers, is_binary)
    X = calculate_candidate_vectors(x_lb,X_lb)

    ub, x_ub = qcqp_ub(X, C, d, P, q, r, δ, quad_cons_data, integers, is_mixed)
    x_cur, X_cur = x_lb, X_lb
    UB, LB = ub, lb
    if !res_root
        println("infeasible")
        return x_ub, UB, 0, 0
    end
    nodes_list = []
    while total_time < 3600
        println(LB, " ", UB)

        if UB - LB < δ
            println("here")
            break
        end

        C_r, d_r, C_l, d_l, is_bin = branch(x_cur, X_cur, C, d, integers, δ, UB)
        bin_hyper += is_bin
        eigen_hyper += 1 - is_bin

        res_r, lb_r, x_lb_r, X_lb_r, UB, x_ub = solve_child(UB, x_ub, C_r, d_r, P, q, r, quad_cons_data, use_lmi, integers, is_binary, is_mixed)
        res_l, lb_l, x_lb_l, X_lb_l, UB, x_ub = solve_child(UB, x_ub, C_l, d_l, P, q, r, quad_cons_data, use_lmi, integers, is_binary, is_mixed)

        if res_r && lb_r <= UB + δ
            push!(nodes_list,[lb_r,x_lb_r, X_lb_r,C_r,d_r])
        end

        if res_l && lb_l <= UB + δ
            push!(nodes_list,[lb_l,x_lb_l, X_lb_l,C_l,d_l])
        end
        
        if isempty(nodes_list)
            println("not here")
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

#####################    Experiments       #######################

δ = 1e-4
use_lmi = false
is_binary = false
is_mixed = true

obj_vals_total = []
times_total = []
bin_depths = []
eigen_depths = []

# Problem 1
n, L = 20, 10
C1 = [-3,7,0,-5,1,1,0,2,-1,1]
C2 = [7,0,-5,1,1,0,2,-1,-1,1]
C3 = [0,-5,1,1,0,2,-1,-1,-9,1]
C4 = [-5,1,1,0,2,-1,-1,-9,3,1]
C5 = [1,1,0,2,-1,-1,-9,3,5,1]
C6 = [1,0,2,-1,-1,-9,3,5,0,1]
C7 = [0,2,-1,-1,-9,3,5,0,0,1]
C8 =[2,-1,-1,-9,3,5,0,0,1,1]
C9 = [-1,-1,-9,3,5,0,0,1,7,1]
C10 = [-1,-9,3,5,0,0,1,7,-7,1]
C11 = [-9,3,5,0,0,1,7,-7,-4,1]
C12 = [3,5,0,0,1,7,-7,-4,-6,1]
C13 = [5,0,0,1,7,-7,-4,-6,-3,1]
C14 = [0,0,1,7,-7,-4,-6,-3,7,1]
C15 = [0,1,7,-7,-4,-6,-3,7,0,1]
C16 = [1,7,-7,-4,-6,-3,7,0,-5,1]
C17 = [7,-7,-4,-6,-3,7,0,-5,1,1]
C18 = [-7,-4,-6,-3,7,0,-5,1,1,1]
C19 = [-4,-6,-3,7,0,-5,1,1,0,1]
C20 = [-6,-3,7,0,-5,1,1,0,2,1]
C_1 = hcat(C1,C2,C3,C4,C5,C6,C7,C8,C9,C10)
C_2 = hcat(C11,C12,C13,C14,C15,C16,C17,C18,C19,C20)
C = hcat(C_1,C_2)
d = [-5,2,-1,-3,5,4,-1,0,9,40]
C_init, d_init = C, d
id_mat = zeros(n,n) + I
P = -0.5*id_mat
q = 2*ones(n)
r = -2*n
quad_cons_data = []
# println("warmup")
# rpt_bb_qcqp(C,d,P,q,r,quad_cons_data,δ,use_lmi, is_binary, is_mixed)
# println("end warmup")
t1 = time_ns()
problem1 = false
if problem1
    x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_qcqp(C,d,P,q,r,quad_cons_data,δ,use_lmi, is_binary, is_mixed)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, -obj_opt)
    push!(times_total, total_time)
    push!(bin_depths, bin_depth)
    push!(eigen_depths, eigen_depth)
    println(-obj_opt, " ", total_time)
end
# Problem 2
n, L = 20, 10
C1 = [-3,7,0,-5,1,1,0,2,-1,1]
C2 = [7,0,-5,1,1,0,2,-1,-1,1]
C3 = [0,-5,1,1,0,2,-1,-1,-9,1]
C4 = [-5,1,1,0,2,-1,-1,-9,3,1]
C5 = [1,1,0,2,-1,-1,-9,3,5,1]
C6 = [1,0,2,-1,-1,-9,3,5,0,1]
C7 = [0,2,-1,-1,-9,3,5,0,0,1]
C8 =[2,-1,-1,-9,3,5,0,0,1,1]
C9 = [-1,-1,-9,3,5,0,0,1,7,1]
C10 = [-1,-9,3,5,0,0,1,7,-7,1]
C11 = [-9,3,5,0,0,1,7,-7,-4,1]
C12 = [3,5,0,0,1,7,-7,-4,-6,1]
C13 = [5,0,0,1,7,-7,-4,-6,-3,1]
C14 = [0,0,1,7,-7,-4,-6,-3,7,1]
C15 = [0,1,7,-7,-4,-6,-3,7,0,1]
C16 = [1,7,-7,-4,-6,-3,7,0,-5,1]
C17 = [7,-7,-4,-6,-3,7,0,-5,1,1]
C18 = [-7,-4,-6,-3,7,0,-5,1,1,1]
C19 = [-4,-6,-3,7,0,-5,1,1,0,1]
C20 = [-6,-3,7,0,-5,1,1,0,2,1]
C_1 = hcat(C1,C2,C3,C4,C5,C6,C7,C8,C9,C10)
C_2 = hcat(C11,C12,C13,C14,C15,C16,C17,C18,C19,C20)
C = hcat(C_1,C_2)
d = [-5,2,-1,-3,5,4,-1,0,9,40]
C_init, d_init = C, d
id_mat = zeros(n,n) + I
P = -0.5*id_mat
q = -5*ones(n)
r = -12.5*n
quad_cons_data = []
t1 = time_ns()

problem2 = false
if problem2
    x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_qcqp(C,d,P,q,r,quad_cons_data,δ,use_lmi, is_binary, is_mixed)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, -obj_opt)
    push!(times_total, total_time)
    push!(bin_depths, bin_depth)
    push!(eigen_depths, eigen_depth)
    println(-obj_opt, " ", total_time)
end
# Problem 3
C = CSV.read("../Data/QCQP/QCQP_P3_C.csv", DataFrame, header=false)
d = CSV.read("../Data/QCQP/QCQP_P3_d.csv", DataFrame, header=false)
P = CSV.read("../Data/QCQP/QCQP_P3_P.csv", DataFrame, header=false)
q = CSV.read("../Data/QCQP/QCQP_P3_q.csv", DataFrame, header=false)
C = Matrix(C[:,:])
d = Vector(d[:,1])
P = Matrix(P[:,:])
q = Vector(q[:,1])
L, n = size(C)
r = 0
quad_cons_data = []
t1 = time_ns()

problem3 = false
if problem3
    x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_qcqp(C,d,P,q,r,quad_cons_data,δ,use_lmi, is_binary, is_mixed)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, -obj_opt)
    push!(times_total, total_time)
    push!(bin_depths, bin_depth)
    push!(eigen_depths, eigen_depth)
    println(-obj_opt, " ", total_time)
end
# Problem 4
C = CSV.read("../Data/QCQP/QCQP_P4_C.csv", DataFrame, header=false)
d = CSV.read("../Data/QCQP/QCQP_P4_d.csv", DataFrame, header=false)
P = CSV.read("../Data/QCQP/QCQP_P4_P.csv", DataFrame, header=false)
q = CSV.read("../Data/QCQP/QCQP_P4_q.csv", DataFrame, header=false)
C = Matrix(C[:,:])
d = Vector(d[:,1])
P = Matrix(P[:,:])
q = Vector(q[:,1])
r = 0
quad_cons_data = []
L, n = size(C)

problem4 = false
if problem4
    t1 = time_ns()
    x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_qcqp(C,d,P,q,r,quad_cons_data,δ,use_lmi, is_binary, is_mixed)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, -obj_opt)
    push!(times_total, total_time)
    push!(bin_depths, bin_depth)
    push!(eigen_depths, eigen_depth)
    println(-obj_opt, " ", total_time)
end
# Problem 5
C = CSV.read("../Data/QCQP/QCQP_P5_C.csv", DataFrame, header=false)
d = CSV.read("../Data/QCQP/QCQP_P5_d.csv", DataFrame, header=false)
P = CSV.read("../Data/QCQP/QCQP_P5_P.csv", DataFrame, header=false)
q = CSV.read("../Data/QCQP/QCQP_P5_q.csv", DataFrame, header=false)
C = Matrix(C[:,:])
d = Vector(d[:,1])
P = Matrix(P[:,:])
q = Vector(q[:,1])
r = 0
quad_cons_data = []
L, n = size(C)
t1 = time_ns()
problem5 = true
if problem5
    x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_qcqp(C,d,P,q,r,quad_cons_data,δ,use_lmi, is_binary, is_mixed)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, -obj_opt)
    push!(times_total, total_time)
    push!(bin_depths, bin_depth)
    push!(eigen_depths, eigen_depth)
    println(-obj_opt, " ", total_time)
    println(x_opt)
end
# Problem 6
n, m = 8, 4
C = CSV.read("../Data/QCQP/QCQP_P6_C.csv", DataFrame, header=false)
d = CSV.read("../Data/QCQP/QCQP_P6_d.csv", DataFrame, header=false)
P_mat = CSV.read("../Data/QCQP/QCQP_P6_P.csv", DataFrame, header=false)
q_mat = CSV.read("../Data/QCQP/QCQP_P6_q.csv", DataFrame, header=false)
r_mat = CSV.read("../Data/QCQP/QCQP_P6_r.csv", DataFrame, header=false)
C = Matrix(C[:,:])
d = Vector(d[:,1])
P_mat = Matrix(P_mat[:,:])
q_mat = Matrix(q_mat[:,:])
r_mat = Vector(r_mat[:,1])
P = P_mat[:,1:n]
q = q_mat[:,1]
r = r_mat[1]
quad_cons_data = []
cnt = 2
for i in 1:m
    P1 = P_mat[:,i*n+1:(i+1)*n]
    q1 = q_mat[:,cnt]
    r1 = r_mat[cnt]
    push!(quad_cons_data,[P1,q1,r1])
    global cnt += 1
end
problem6 = true
if problem6
    t1 = time_ns()
    x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_qcqp(C,d,P,q,r,quad_cons_data,δ,use_lmi, is_binary, is_mixed)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, -obj_opt)
    push!(times_total, total_time)
    push!(bin_depths, bin_depth)
    push!(eigen_depths, eigen_depth)
    println(-obj_opt, " ", total_time)
end
# Problem 7
n, m = 12, 6
C = CSV.read("../Data/QCQP/QCQP_P7_C.csv", DataFrame, header=false)
d = CSV.read("../Data/QCQP/QCQP_P7_d.csv", DataFrame, header=false)
P_mat = CSV.read("../Data/QCQP/QCQP_P7_P.csv", DataFrame, header=false)
q_mat = CSV.read("../Data/QCQP/QCQP_P7_q.csv", DataFrame, header=false)
r_mat = CSV.read("../Data/QCQP/QCQP_P7_r.csv", DataFrame, header=false)
C = Matrix(C[:,:])
d = Vector(d[:,1])
P_mat = Matrix(P_mat[:,:])
q_mat = Matrix(q_mat[:,:])
r_mat = Vector(r_mat[:,1])
P = P_mat[:,1:n]
q = q_mat[:,1]
r = r_mat[1]
quad_cons_data = []
cnt = 2
for i in 1:m
    P1 = P_mat[:,(i*n+1):(i+1)*n]
    q1 = q_mat[:,cnt]
    r1 = r_mat[cnt]
    push!(quad_cons_data,[P1,q1,r1])
    global cnt += 1
end
problem7 = false
if problem7
    t1 = time_ns()
    x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_qcqp(C,d,P,q,r,quad_cons_data,δ,use_lmi, is_binary, is_mixed)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, -obj_opt)
    push!(times_total, total_time)
    push!(bin_depths, bin_depth)
    push!(eigen_depths, eigen_depth)
    println(-obj_opt, " ", total_time)
end


# Problem 8
n, m = 16, 8
C = CSV.read("../Data/QCQP/QCQP_P8_C.csv", DataFrame, header=false)
d = CSV.read("../Data/QCQP/QCQP_P8_d.csv", DataFrame, header=false)
P_mat = CSV.read("../Data/QCQP/QCQP_P8_P.csv", DataFrame, header=false)
q_mat = CSV.read("../Data/QCQP/QCQP_P8_q.csv", DataFrame, header=false)
r_mat = CSV.read("../Data/QCQP/QCQP_P8_r.csv", DataFrame, header=false)
C = Matrix(C[:,:])
d = Vector(d[:,1])
P_mat = Matrix(P_mat[:,:])
q_mat = Matrix(q_mat[:,:])
r_mat = Vector(r_mat[:,1])
P = P_mat[:,1:n]
q = q_mat[:,1]
r = r_mat[1]
quad_cons_data = []
cnt = 2
for i in 1:m
    P1 = P_mat[:,(i*n+1):(i+1)*n]
    q1 = q_mat[:,cnt]
    r1 = r_mat[cnt]
    push!(quad_cons_data,[P1,q1,r1])
    global cnt += 1
end
problem8 = false
if problem8
    t1 = time_ns()
    x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_qcqp(C,d,P,q,r,quad_cons_data,δ,use_lmi, is_binary, is_mixed)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, -obj_opt)
    push!(times_total, total_time)
    push!(bin_depths, bin_depth)
    push!(eigen_depths, eigen_depth)
    println(-obj_opt, " ", total_time)
end

# Problem 9
n, m = 30, 15
C = CSV.read("../Data/QCQP/QCQP_P9_C.csv", DataFrame, header=false)
d = CSV.read("../Data/QCQP/QCQP_P9_d.csv", DataFrame, header=false)
P_mat = CSV.read("../Data/QCQP/QCQP_P9_P.csv", DataFrame, header=false)
q_mat = CSV.read("../Data/QCQP/QCQP_P9_q.csv", DataFrame, header=false)
r_mat = CSV.read("../Data/QCQP/QCQP_P9_r.csv", DataFrame, header=false)
C = Matrix(C[:,:])
d = Vector(d[:,1])
P_mat = Matrix(P_mat[:,:])
q_mat = Matrix(q_mat[:,:])
r_mat = Vector(r_mat[:,1])
P = P_mat[:,1:n]
q = q_mat[:,1]
r = r_mat[1]
quad_cons_data = []
cnt = 2
for i in 1:m
    P1 = P_mat[:,(i*n+1):(i+1)*n]
    q1 = q_mat[:,cnt]
    r1 = r_mat[cnt]
    push!(quad_cons_data,[P1,q1,r1])
    global cnt += 1
end
problem9 = false
if problem9
    t1 = time_ns()
    x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_qcqp(C,d,P,q,r,quad_cons_data,δ,use_lmi, is_binary, is_mixed)
    t2 = time_ns()
    println(obj_opt)
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, -obj_opt)
    push!(times_total, total_time)
    push!(bin_depths, bin_depth)
    push!(eigen_depths, eigen_depth)
    println(-obj_opt, " ", total_time)
end
# Problem 10
n, m = 40, 20
C = CSV.read("../Data/QCQP/QCQP_P10_C.csv", DataFrame, header=false)
d = CSV.read("../Data/QCQP/QCQP_P10_d.csv", DataFrame, header=false)
P_mat = CSV.read("../Data/QCQP/QCQP_P10_P.csv", DataFrame, header=false)
q_mat = CSV.read("../Data/QCQP/QCQP_P10_q.csv", DataFrame, header=false)
r_mat = CSV.read("../Data/QCQP/QCQP_P10_r.csv", DataFrame, header=false)
C = Matrix(C[:,:])
d = Vector(d[:,1])
P_mat = Matrix(P_mat[:,:])
q_mat = Matrix(q_mat[:,:])
r_mat = Vector(r_mat[:,1])
P = P_mat[:,1:n]
q = q_mat[:,1]
r = r_mat[1]
quad_cons_data = []
cnt = 2
for i in 1:m
    P1 = P_mat[:,(i*n+1):(i+1)*n]
    q1 = q_mat[:,cnt]
    r1 = r_mat[cnt]
    push!(quad_cons_data,[P1,q1,r1])
    global cnt += 1
end
problem10 = false
if problem10
    t1 = time_ns()
    x_opt, obj_opt, bin_depth, eigen_depth = rpt_bb_qcqp(C,d,P,q,r,quad_cons_data,δ,use_lmi, is_binary, is_mixed)
    t2 = time_ns()
    println(obj_opt)
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, -obj_opt)
    push!(times_total, total_time)
    push!(bin_depths, bin_depth)
    push!(eigen_depths, eigen_depth)
end
results = DataFrame("Instance"=>1:length(obj_vals_total), "Obj_Val"=>obj_vals_total, "Times"=>times_total, "Bin Depth"=>bin_depths, "Eigen Depth"=> eigen_depths)

display(results)
