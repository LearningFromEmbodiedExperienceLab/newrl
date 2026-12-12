
# Atomic replacement changes the inode even on two refreshes in the same second.
zmodload -F zsh/stat b:zstat
typeset -g _newrl_cache_file=${${(%):-%x}:A}
typeset -ga _newrl_cache_id
zstat -A _newrl_cache_id +inode "$_newrl_cache_file"

_newrl() {
    local node=newrl next key project word
    local -a options cache_id
    local -i i
    if zstat -A cache_id +inode "$_newrl_cache_file" 2>/dev/null &&
       [[ $cache_id[1] != $_newrl_cache_id[1] ]]; then
        source "$_newrl_cache_file" || return 1
    fi
    for (( i = 2; i < CURRENT; i++ )); do
        (( ${+_newrl_commands[$node]} )) || break
        next=${words[i]}
        options=(${=_newrl_commands[$node]})
        (( ${options[(Ie)$next]} )) || return 1
        node+=:$next
    done

    if [[ $words[CURRENT-1] == --project || $PREFIX == --project=* ]]; then
        [[ $PREFIX != --project=* ]] || compset -P '*='
        if [[ $PREFIX == */* ]]; then
            _directories
        else
            compadd -- "${_newrl_projects[@]}"
        fi
    elif [[ $PREFIX == -* ]]; then
        options=(${=_newrl_flags[$node]})
        compadd -- $options
    elif (( ${+_newrl_commands[$node]} )); then
        options=(${=_newrl_commands[$node]})
        compadd -- $options
    elif [[ $node == newrl:project:(update|remove) ]]; then
        compadd -- "${_newrl_checkouts[@]}"
    elif [[ $PREFIX == *=* ]]; then
        key="${node}:${PREFIX%%=*}"
        [[ $key != *:task.robots.* ]] || key="${node}:task.robots.robot"
        (( ${+_newrl_values[$key]} )) || return 1
        compset -P '*=' || return 1
        options=(${=_newrl_values[$key]})
        if [[ $key == *:task.robots.robot ]]; then
            for (( i = 3; i < CURRENT; i++ )); do
                word=$words[i]
                if [[ $word == --project ]]; then
                    project=${words[i+1]:t}
                elif [[ $word == --project=* ]]; then
                    project=${${word#*=}:t}
                elif [[ $word == (task|algo)=*:* ]]; then
                    project=${${word#*=}%%:*}
                else
                    continue
                fi
                options+=(${=_newrl_values[robots:$project]})
            done
        fi
        compadd -S '' -- $options
    else
        options=(${=_newrl_keys[$node]})
        if [[ $PREFIX != *.* ]]; then
            options=(${options:#*.*})
        fi
        (( $#options )) || return 1
        compadd -S '=' -- $options
    fi
}

autoload -Uz compinit
(( ${+functions[_complete]} )) || compinit
compdef _newrl newrl
